"""Envio continuo de ordens Rise/Fall 5m e inscricao de liquidacao."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from src.application.services.orchestrator.api_maintenance_guard import handle_broker_maintenance_error
from src.application.services.orchestrator.execution_proposal import (
    is_retriable_proposal_error,
    proposal_retry_scales,
    proposal_stake_attempts,
)
from src.application.services.orchestrator.laya_sizing import is_initial_laya_order
from src.application.services.orchestrator.purchase_intent import PurchaseIntent
from src.application.services.orchestrator.settlement_backfill import subscribe_open_contract
from src.domain.models.trade import Contract, TradeDirection
from src.infrastructure.handlers.trade_handler_errors import (
    PurchaseOutcomeUnknownError,
    SpotSlippageVetoError,
    StaleProposalSessionError,
)
from src.infrastructure.telemetry.otel_tracer import trace_span


async def _subscribe_open_contract_background(ws: Any, contract_id: int, *, timeout: float, cid: str) -> None:
    """Inscreve liquidacao em background para nao bloquear o ciclo."""
    logger = logging.getLogger("AETH")
    try:
        await subscribe_open_contract(ws, int(contract_id), timeout=timeout)
    except Exception as exc:
        logger.warning("[%s] SETTLE.settle_subscribe: subscribe cid=%s falhou: %s", cid, int(contract_id), exc)


def _aligned_m5_duration(duration: int, signal_epoch: Any, now: float | None = None) -> tuple[int, str]:
    """Alinha expiracao a fronteira M5 (epoch + 600) em segundos para eliminar deriva acumulada."""
    if int(duration) == 5 and isinstance(signal_epoch, (int, float)) and int(signal_epoch) > 0:
        current = time.time() if now is None else float(now)
        remaining = int(int(signal_epoch) + 600 - current)
        if 15 <= remaining < 300:
            return remaining, "s"
    return int(duration), "m"


async def place_order(
    executor: Any,
    symbol: str,
    direction: TradeDirection,
    stake: float,
    duration: int = 5,
    metrics: dict[str, Any] | None = None,
) -> Contract | None:
    """Envia proposta e compra Rise/Fall 5m via Deriv e agenda liquidacao."""
    logger = logging.getLogger("AETH")
    cid = f"C{int(getattr(executor.orch, '_active_cycle_id', 1)):04d}"
    exec_cfg = executor.orch.config.get("orchestrator", {}).get("execution", {})
    risk_cfg = executor.orch.config.get("risk_management", {})
    stake_min = float(risk_cfg.get("params", {}).get("stake_min", 1.0))
    order_duration, order_unit = _aligned_m5_duration(duration, (metrics or {}).get("_order_candle_epoch"))
    params: dict[str, Any] = {
        "contract_type": "CALL",
        "duration": order_duration,
        "duration_unit": order_unit,
        "stake_min": stake_min,
    }
    if metrics and "laya_probability" in metrics:
        params["_laya_sizing"] = {
            "probability": metrics["laya_probability"],
            "pending": executor.orch.risk_manager.pending_loss,
            "config": risk_cfg,
            "initial": is_initial_laya_order(executor.orch),
            "paroli_step": int(getattr(executor.orch.risk_manager, "paroli_step", 0) or 0),
            "paroli_last_stake": float(getattr(executor.orch.risk_manager, "paroli_last_stake", 0.0) or 0.0),
            "paroli_last_profit": float(getattr(executor.orch.risk_manager, "paroli_last_profit", 0.0) or 0.0),
            "on_balance": lambda bal: setattr(executor.orch.state, "balance", float(bal)),
        }
        params["_signal_candle_epoch"] = metrics.get("_order_candle_epoch")
        skip_policy = executor.orch.config.get("laya", {}).get("skip_policy", {})
        max_delay = float(skip_policy.get("max_entry_delay_seconds", 0.0) or 0.0)
        params["entry_window_seconds"] = max_delay if skip_policy.get("enabled") and max_delay > 0 else 300
        if "market_ws" in vars(executor.orch):
            params["entry_window_seconds"] = min(30, params["entry_window_seconds"])
            params["_purchase_intent"] = PurchaseIntent(
                executor.orch, symbol, params["_signal_candle_epoch"], direction.name
            )
        params["_indicator_model_version"] = metrics.get("laya_model_version", "convaiinnovations/laya")
        max_slip_atr = float(exec_cfg.get("max_adverse_spot_slippage_atr", 0.0) or 0.0)
        if max_slip_atr > 0.0 and metrics.get("candle_close") is not None and metrics.get("atr_14") is not None:
            params["_laya_spot_guard"] = {
                "candle_close": float(metrics["candle_close"]),
                "atr_14": float(metrics["atr_14"]),
                "max_slip_atr": max_slip_atr,
            }
    attempts = proposal_stake_attempts(float(stake), stake_min, proposal_retry_scales(exec_cfg))
    if not attempts:
        return None
    contract: Contract | None = None
    last_error: Exception | None = None
    with trace_span("trade.place_order", attributes={"symbol": str(symbol), "direction": direction.name}):
        for attempt_stake in attempts:
            try:
                buy = executor.orch.trade_handler.buy_with_parameters
                try:
                    contract = await buy(symbol, direction, attempt_stake, params=params)
                except StaleProposalSessionError:
                    contract = await buy(symbol, direction, attempt_stake, params=params)
                stake = float(attempt_stake)
                break
            except SpotSlippageVetoError as exc:
                if (inst := getattr(executor.orch, "business_instrumentor", None)) is not None and hasattr(
                    inst, "runtime"
                ):
                    inst.runtime.record_spot_slippage(0.0, vetoed=True)
                logger.info("SKIP | %s M5 | motivo=%s", symbol, exc)
                return None
            except PurchaseOutcomeUnknownError:
                raise
            except RuntimeError as exc:
                last_error = exc
                if handle_broker_maintenance_error(executor.orch, exc):
                    raise
                if not is_retriable_proposal_error(exc) or attempt_stake == attempts[-1]:
                    raise
    if contract is None:
        raise last_error or RuntimeError("Erro na proposta: falha desconhecida")
    logger.info(
        "EXEC | %s %s | stake=$%.2f | payout=$%.2f | cid=%s",
        symbol,
        direction.name,
        float(contract.buy_price or stake),
        float(contract.payout or 0.0),
        int(contract.contract_id),
    )
    if metrics and metrics.get("candle_close") is not None:
        close_t = float(metrics["candle_close"])
        spot = getattr(contract, "entry_spot", None)
        spot_txt = f"{float(spot):.4f}" if spot is not None else "pending"
        diff_txt = f"{float(spot) - close_t:+.4f}" if spot is not None else "n/a"
        logger.info(
            "EXEC_SPOT | %s %s | close_t=%.4f | entry_spot=%s | diff=%s",
            symbol,
            direction.name,
            close_t,
            spot_txt,
            diff_txt,
        )
        if spot is None:
            pending = vars(executor.orch).setdefault("_pending_exec_spot", {})
            if isinstance(pending, dict):
                pending[int(contract.contract_id)] = (symbol, direction.name, close_t)
    inst = getattr(executor.orch, "business_instrumentor", None)
    if inst is not None:
        inst.record_cycle(str(symbol), is_execution=True, reason="laya_continuo")
        if hasattr(inst, "runtime"):
            inst.runtime.record_quote_payout(str(symbol), float(contract.buy_price), float(contract.payout))
            atr_14 = float(getattr(executor.orch, "_last_atr_14", 0.0) or 0.0)
            spot = getattr(contract, "entry_spot", None)
            if atr_14 > 0.0 and spot is not None and metrics and metrics.get("candle_close") is not None:
                inst.runtime.record_spot_slippage(abs(float(spot) - float(metrics["candle_close"])) / atr_14)
        if metrics and "laya_probability" in metrics and hasattr(inst, "track_contract_probability"):
            inst.track_contract_probability(int(contract.contract_id), float(metrics["laya_probability"]))
    executor.orch.risk_manager.contract_to_symbol[contract.contract_id] = symbol
    req_timeout = float(exec_cfg.get("settlement_request_timeout_seconds", 30.0))
    if str(getattr(executor.orch, "trading_transport", "ws")).lower() != "rest":
        asyncio.create_task(
            _subscribe_open_contract_background(
                executor.orch.ws, int(contract.contract_id), timeout=req_timeout, cid=cid
            )
        )
    if "_purchase_intent" in params:
        executor.orch._confirmed_purchase_intent = params["_purchase_intent"]
    return contract
