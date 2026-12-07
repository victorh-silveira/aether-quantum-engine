"""Entrada do ciclo continuo M5 no R_10 com decisao binaria 100% Laya e SKIP configuravel."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from src.application.services.orchestrator import laya_cycle_audit
from src.application.services.orchestrator.cycle_indicators_logger import log_laya_cycle_decision, log_laya_cycle_sizing
from src.application.services.orchestrator.laya_sizing import PreliminaryQuoteUnavailableError, quote_laya_sizing
from src.application.services.orchestrator.orchestrator_data_signature import m5_boundary_epoch
from src.application.services.orchestrator.orchestrator_state_restore import mark_bar_processed
from src.application.services.orchestrator.session_persistence_barrier import session_persistence_blocks_trading_cycle
from src.application.services.orchestrator.settlement_queue_ops import process_redis_settlement_queue
from src.application.services.orchestrator.trading_cycle_entry_guards import (
    commit_trading_cycle_data_signature,
    mark_boundary_cycle_evaluated,
    mark_cycle_attempt_complete,
    trading_cycle_entry_allowed,
)
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.risk.kelly_recovery import sizing_from_config
from src.domain.services.laya_skip_policy import evaluate_laya_skip, laya_entry_delay_reason
from src.infrastructure.handlers.trade_handler_errors import SignalExpiredError
from src.infrastructure.telemetry.otel_tracer import current_trace_id, flush_otlp_spans_async, trace_span
from src.presentation.terminal.log_context import bind_log_context, clear_log_context


__all__ = ("trading_cycle_entry_allowed", "prepare_orchestrator_run_loop", "run_trading_cycle_if_ready")


def prepare_orchestrator_run_loop(orch: Any) -> None:
    """Inicializa estado do loop continuo apos conexao e sincronia de velas M5."""
    orch._last_cluster_cycle_end = 0.0
    orch._cooldown_until = 0.0
    orch._api_maintenance_until = 0.0
    orch._api_maintenance_logged_until = 0.0
    orch._session_persistence_write_active = False
    orch._stream_warmed_up_at = 0.0
    orch._warm_up_logged_until = 0.0
    orch._settlement_wait_logged = False
    orch.running = True
    laya = (getattr(orch, "config", None) or {}).get("laya", {})
    skip_policy = laya.get("skip_policy", {})
    orch.logger.info(
        "INIT: Laya System 1 ativo | simbolo=%s | timeframe=M5 (300s) | skip_policy=%s | corte=%.2f%% | invert_demo=%s | minoria_demo=%.2fpp | bollinger_demo=%s | consenso_bb_demo=%s",
        orch.anchor,
        "ativo" if skip_policy.get("enabled", False) else "desativado",
        float(skip_policy.get("min_probability", 0.0) or 0.0) * 100.0,
        bool(laya.get("invert_direction_demo", False)),
        float(laya.get("minority_margin_demo_pp", 0.0)),
        laya.get("minority_bollinger_demo_max"),
        laya.get("bollinger_consensus_demo_x") if orch.config.get("trading", {}).get("mode") == "demo" else None,
    )


def _closed_m5_candles(orch: Any, symbol: str) -> list[Any]:
    """Extrai a sequencia contigua mais recente de velas M5 fechadas."""
    candles = list(orch.stream.get_closed_candles(symbol, 300))
    for index in range(len(candles) - 1, 0, -1):
        if candles[index].epoch - candles[index - 1].epoch != 300:
            return candles[index:]
    return candles


async def _execute_laya_cycle(orch: Any, candles: list[Any]) -> bool:
    """Calcula indicadores, consulta Laya, registra logs e envia ordem continua."""
    symbol = str(getattr(orch, "anchor", "R_10") or "R_10")
    bars_win = int(((orch.config or {}).get("laya", {}).get("indicators", {}) or {}).get("bars_window", 250) or 250)
    candles = candles[-max(51, bars_win) :]
    closed_at = candles[-1].epoch + 300
    started_age = max(0.0, time.time() - closed_at)
    if reason := laya_entry_delay_reason(orch.config, started_age):
        orch.logger.info("SKIP | %s M5 | motivo=%s", symbol, reason)
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(symbol, is_execution=False, reason=reason)
        return False
    inference_started = time.monotonic()
    snapshot = compute_indicators(candles, orch.config)
    try:
        decision = await orch.laya.decide(symbol, candles, snapshot.to_dict(), orch.config)
    except ValueError as exc:
        orch.logger.warning("SKIP | %s M5 | motivo=inferencia_invalida | detalhe=%s", symbol, exc)
        return False
    inference_seconds = time.monotonic() - inference_started
    original = decision
    decision, threshold = laya_cycle_audit.apply_demo_decision_policy(
        orch, symbol, snapshot, decision, candles[-1].epoch
    )
    if decision is None:
        return False
    log_laya_cycle_decision(orch, snapshot, decision)
    if (inst := getattr(orch, "business_instrumentor", None)) is not None:
        if hasattr(inst, "runtime"):
            inst.runtime.record_laya_inference(
                decision.latency_ms,
                tokens=int(getattr(orch.laya, "last_context_tokens", 0) or 0),
                dropped=int(getattr(orch.laya, "last_context_dropped", 0) or 0),
                trace_id=current_trace_id(),
            )
        inst.record_inference_radar(
            str(symbol),
            prob=float(decision.probability),
            cal=float(decision.probability),
            margin=abs(float(decision.prob_call) - float(decision.prob_put)),
            edge=0.0,
            conviction=float(decision.confidence),
            direction=decision.direction.name,
            stake_usd=0.0,
        )
    orch._last_candle_close = getattr(candles[-1], "close", None)
    orch._last_atr_14 = float(getattr(snapshot, "atr_14", 0.0) or 0.0)
    balance = float(getattr(orch.state, "balance", 0.0) or 0.0)
    entry_delay = max(0.0, time.time() - closed_at)
    verdict = evaluate_laya_skip(decision, snapshot, orch.config, entry_delay_seconds=entry_delay)
    if threshold is not None:
        laya_cycle_audit.log_shadow_decision(
            orch.logger,
            original,
            None if verdict.should_skip else decision,
            closed_epoch=candles[-1].epoch,
            pct_b=snapshot.bollinger_pct_b,
        )
    if verdict.should_skip:
        stake = (
            sizing_from_config(
                balance,
                decision.probability,
                0.78,
                float(orch.risk_manager.pending_loss),
                orch.config.get("risk_management", {}),
            ).stake
            if balance > 0.0
            else 0.0
        )
        stake_pct = (stake / balance) if balance > 0.0 else 0.0
        log_laya_cycle_sizing(orch, decision, stake, stake_pct, balance)
        orch.logger.info(
            "SKIP | %s M5 | dir=%s | prob=%.2f%% | motivo=%s",
            decision.symbol,
            decision.direction.name,
            decision.probability * 100.0,
            verdict.reason,
        )
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(str(symbol), is_execution=False, reason=verdict.reason)
        return False
    budget = laya_cycle_audit.preliminary_quote_budget(orch.config, max(0.0, time.time() - closed_at))
    quote_started = time.monotonic()
    try:
        if budget <= 0:
            raise TimeoutError
        async with asyncio.timeout(budget):
            sizing = await quote_laya_sizing(orch, decision)
    except (PreliminaryQuoteUnavailableError, TimeoutError) as exc:
        reason = "prazo_cotacao" if isinstance(exc, TimeoutError) else "cotacao_indisponivel"
        orch.logger.info("SKIP | %s M5 | dir=%s | motivo=%s", symbol, decision.direction.name, reason)
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(symbol, is_execution=False, reason=reason)
        return False
    finally:
        laya_cycle_audit.log_cycle_timing(
            orch, symbol, closed_at, started_age, inference_seconds, time.monotonic() - quote_started, budget
        )
    stake = sizing.stake
    stake_pct = (stake / balance) if balance > 0.0 else 0.0
    if (inst := getattr(orch, "business_instrumentor", None)) is not None:
        inst.record_inference_radar(
            str(symbol),
            prob=float(decision.probability),
            cal=float(decision.probability),
            margin=abs(float(decision.prob_call) - float(decision.prob_put)),
            edge=float(getattr(sizing, "edge", 0.0) or 0.0),
            conviction=float(decision.confidence),
            direction=decision.direction.name,
            stake_usd=float(stake),
        )
    log_laya_cycle_sizing(orch, decision, stake, stake_pct, balance)
    min_rate = float(orch.config.get("risk_management", {}).get("params", {}).get("min_payout_rate", 0.0) or 0.0)
    if min_rate > 0.0 and sizing.payout_rate < min_rate:
        reason = f"payout_baixo({sizing.payout_rate:.2f}<{min_rate:.2f})"
        orch.logger.info(
            "SKIP | %s M5 | dir=%s | prob=%.2f%% | motivo=%s",
            decision.symbol,
            decision.direction.name,
            decision.probability * 100.0,
            reason,
        )
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(str(symbol), is_execution=False, reason="payout_baixo")
        return False
    if stake <= 0.0:
        orch.logger.info(
            "SKIP | %s M5 | dir=%s | prob=%.2f%% | motivo=sem_edge_kelly(edge=%.2f)",
            decision.symbol,
            decision.direction.name,
            decision.probability * 100.0,
            float(getattr(sizing, "edge", 0.0)),
        )
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(str(symbol), is_execution=False, reason="sem_edge_kelly")
        return False
    if m5_boundary_epoch(orch) != candles[-1].epoch + 300:
        orch.logger.info("M5_WINDOW | janela expirada antes da ordem | epoch=%d", candles[-1].epoch)
        return False
    if session_persistence_blocks_trading_cycle(orch):
        return False
    try:
        executed = await orch.executor.execute_laya_order(decision, stake, candles[-1].epoch)
    except SignalExpiredError as exc:
        orch.logger.info("SKIP | %s M5 | motivo=atraso_vela | %s", symbol, exc)
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(symbol, is_execution=False, reason="atraso_vela")
        return False
    except Exception as exc:
        orch.logger.error(
            "[C%04d] EXEC_ERR | %s %s: %s", orch._active_cycle_id, decision.symbol, decision.direction.name, exc
        )
        return False
    return bool(executed)


async def run_trading_cycle_if_ready(orch: Any) -> bool:
    """Executa um ciclo continuo de decisao Laya e compra Rise/Fall M5."""
    await process_redis_settlement_queue(orch)
    if not trading_cycle_entry_allowed(orch) or orch.is_trading:
        orch._last_cycle_cluster_executed = False
        return False
    orch.is_trading = True
    ran = False
    executed = False
    try:
        if (
            not orch.ws.is_running
            or not vars(orch).get("market_ws", orch.ws).is_running
            or not orch.stream.is_synchronized
        ):
            orch._cycle_block_reason = "stream_sem_sincronia"
            orch.logger.debug("STRM: aguardando sincronia...")
            return False
        candles = _closed_m5_candles(orch, orch.anchor)
        if len(candles) < 51:
            orch._cycle_block_reason = "historico_m5_incompleto"
            orch.logger.debug("STRM: warmup M5 | %s | %d/51 velas fechadas", orch.anchor, len(candles))
            return False
        last_epoch = max(
            int(getattr(orch, "_last_processed_epoch", 0) or 0),
            int(getattr(orch, "_last_laya_candle_epoch", 0) or 0),
        )
        if m5_boundary_epoch(orch) != candles[-1].epoch + 300:
            orch._cycle_block_reason = "vela_m5_ausente"
            orch.logger.debug("M5_WINDOW | aguardando a vela recem-fechada | epoch=%d", candles[-1].epoch)
            return False
        if candles[-1].epoch <= last_epoch:
            orch._cycle_block_reason = "fronteira_avaliada"
            return False
        orch._cycle_seq += 1
        orch._active_cycle_id = orch._cycle_seq
        bind_log_context(cycle_id=orch._active_cycle_id, symbol=orch.anchor)
        mark_boundary_cycle_evaluated(orch)
        with trace_span(
            "aether.trading_cycle",
            attributes={"cycle_id": orch._active_cycle_id, "symbol": orch.anchor},
            new_root=True,
        ):
            executed = await _execute_laya_cycle(orch, candles)
        commit_trading_cycle_data_signature(orch)
        await mark_bar_processed(orch, orch.anchor, candles[-1].epoch)
        orch._last_processed_epoch = candles[-1].epoch
        orch._last_laya_candle_epoch = candles[-1].epoch
        orch._last_cycle_cluster_executed = executed
        ran = True
        return executed
    finally:
        clear_log_context()
        orch.is_trading = False
        if ran:
            mark_cycle_attempt_complete(orch)
            if vars(orch).pop("_idle_block_reason", None):
                orch.logger.info("WATCHDOG: avaliações M5 retomadas")
            await flush_otlp_spans_async()
