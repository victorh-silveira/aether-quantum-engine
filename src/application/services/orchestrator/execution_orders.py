"""Envio continuo de ordens Rise/Fall M1 e inscricao de liquidacao."""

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
from src.application.services.orchestrator.laya_study_cycle import record_study_cycle
from src.application.services.orchestrator.purchase_intent import PurchaseIntent
from src.application.services.orchestrator.risk_brakes_guard import refresh_kill_switch_state, risk_brakes_block_reason
from src.application.services.orchestrator.settlement_backfill import subscribe_open_contract
from src.domain.models.laya_execution import (
    LayaEntryWindow,
    laya_contract_duration_seconds,
    laya_cycle_granularity,
    laya_entry_window_seconds,
    laya_execution_mode,
)
from src.domain.models.trade import Contract, TradeDirection
from src.infrastructure.handlers.trade_handler_errors import (
    PurchaseOutcomeUnknownError,
    SpotSlippageVetoError,
    StaleProposalSessionError,
)
from src.infrastructure.telemetry.otel_tracer import current_trace_id, trace_span


async def _subscribe_open_contract_background(ws: Any, contract_id: int, *, timeout: float, cid: str) -> None:
    """Inscreve liquidacao em background para nao bloquear o ciclo."""
    logger = logging.getLogger("AETH")
    try:
        await subscribe_open_contract(ws, int(contract_id), timeout=timeout)
    except Exception as exc:
        logger.warning("[%s] SETTLE.settle_subscribe: subscribe cid=%s falhou: %s", cid, int(contract_id), exc)


async def place_order(
    executor: Any,
    symbol: str,
    direction: TradeDirection,
    stake: float,
    duration: int = 5,
    metrics: dict[str, Any] | None = None,
) -> Contract | None:
    """Envia proposta e compra Rise/Fall M1 via Deriv e agenda liquidacao."""
    logger = logging.getLogger("AETH")
    cid = f"C{int(getattr(executor.orch, '_active_cycle_id', 1)):04d}"
    exec_cfg = executor.orch.config.get("orchestrator", {}).get("execution", {})
    risk_cfg = executor.orch.config.get("risk_management", {})
    stake_min = float(risk_cfg.get("params", {}).get("stake_min", 1.0))
    params: dict[str, Any] = {
        "contract_type": "CALL",
        "duration": duration,
        "duration_unit": "m",
        "stake_min": stake_min,
    }
    if metrics and "laya_probability" in metrics:
        mode = laya_execution_mode(executor.orch.config)
        evidence = metrics.get("study_evidence")
        if mode == "shadow" or evidence is None:
            return None
        gran = laya_cycle_granularity(executor.orch.config)
        window = LayaEntryWindow(
            int(metrics["_order_candle_epoch"]), laya_entry_window_seconds(executor.orch.config), gran
        )
        if window.remaining(time.time()) <= 0.0:
            return None
        contract_seconds = laya_contract_duration_seconds(executor.orch.config)
        params.update(
            duration=contract_seconds // 60,
            _laya_window=window,
            _laya_study=evidence,
            _purchase_intent=PurchaseIntent(
                executor.orch,
                symbol,
                window.candle_epoch,
                direction.name,
                signal_period_seconds=gran,
                duration_seconds=contract_seconds,
                cycle_closed_at=window.closed_at,
            ),
            laya_score_call=metrics["laya_prob_call"],
            laya_score_put=metrics["laya_prob_put"],
            _laya_pending_loss=float(getattr(getattr(executor.orch, "risk_manager", None), "pending_loss", 0.0) or 0.0),
            _laya_initial=is_initial_laya_order(executor.orch),
            _laya_spot_guard={
                "candle_close": metrics.get("candle_close"),
                "atr_14": metrics.get("atr_14"),
                "max_slip_atr": float(exec_cfg.get("max_adverse_spot_slippage_atr", 0.15)),
                "signal_signature": metrics["laya_signal_signature"],
            },
        )
    risk_cfg = executor.orch.config.get("risk_management", {})
    sizing_cfg = risk_cfg.get("sizing") if isinstance(risk_cfg, dict) else {}
    fixed_min = isinstance(sizing_cfg, dict) and str(sizing_cfg.get("mode") or "").strip().lower() == "fixed_min"
    attempts = (
        [float(stake)]
        if "_laya_study" in params or fixed_min
        else proposal_stake_attempts(float(stake), stake_min, proposal_retry_scales(exec_cfg))
    )
    if not attempts:
        return None
    contract: Contract | None = None
    last_error: Exception | None = None
    with trace_span("trade.place_order", attributes={"symbol": str(symbol), "direction": direction.name}):
        attempt_index = 0
        while True:
            await refresh_kill_switch_state(executor.orch)
            if (brake_reason := risk_brakes_block_reason(executor.orch, quote_phase="send")) is not None:
                logger.info("SKIP | %s | motivo=%s", symbol, brake_reason)
                return None
            attempt_stake = attempts[attempt_index]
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
                tf = f"M{max(1, laya_cycle_granularity(getattr(executor.orch, 'config', None)) // 60)}"
                executor.orch._laya_veto_reason = "derrapagem_adversa"
                logger.info("SKIP | %s %s | motivo=%s", symbol, tf, exc)
                return None
            except PurchaseOutcomeUnknownError:
                if "_laya_study" in params:
                    executor.orch._laya_intent_check_pending = True
                    record_study_cycle(
                        executor.orch,
                        params["_laya_window"].closed_at,
                        "pending",
                        study_id=params["_laya_study"].study_id,
                    )
                raise
            except RuntimeError as exc:
                last_error = exc
                if handle_broker_maintenance_error(executor.orch, exc):
                    raise
                if not is_retriable_proposal_error(exc) or attempt_stake == attempts[-1]:
                    raise
                attempt_index += 1
    if contract is None:
        raise last_error or RuntimeError("Erro na proposta: falha desconhecida")
    if "_laya_study" in params:
        record_study_cycle(
            executor.orch,
            params["_laya_window"].closed_at,
            "filled",
            int(contract.contract_id),
            study_id=params["_laya_study"].study_id,
        )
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
        prop_spot = (params.get("_laya_spot_guard") or {}).get("proposal_spot")
        prop_txt = f"{float(prop_spot):.4f}" if prop_spot is not None else "n/a"
        spot = getattr(contract, "entry_spot", None)
        spot_txt = f"{float(spot):.4f}" if spot is not None else "pending"
        diff_txt = f"{float(spot) - close_t:+.4f}" if spot is not None else "n/a"
        logger.info(
            "EXEC_SPOT | %s %s | close_t=%.4f | prop_spot=%s | entry_spot=%s | diff=%s",
            symbol,
            direction.name,
            close_t,
            prop_txt,
            spot_txt,
            diff_txt,
        )
        if spot is None:
            pending = vars(executor.orch).setdefault("_pending_exec_spot", {})
            if isinstance(pending, dict):
                pending[int(contract.contract_id)] = (
                    symbol,
                    direction.name,
                    close_t,
                    prop_spot,
                    current_trace_id() or "",
                )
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
