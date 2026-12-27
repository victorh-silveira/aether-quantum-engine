"""Entrada do ciclo contínuo no R_10 com decisão binária Laya e SKIP configurável."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from src.application.services.orchestrator import contract_observer, laya_cycle_audit, laya_study_cycle, m1_shadow
from src.application.services.orchestrator.cycle_indicators_logger import log_laya_cycle_decision, log_laya_cycle_sizing
from src.application.services.orchestrator.laya_sizing import PreliminaryQuoteUnavailableError, quote_laya_sizing
from src.application.services.orchestrator.laya_study_cycle import record_study_cycle, study_evidence
from src.application.services.orchestrator.orchestrator_data_signature import m5_boundary_epoch
from src.application.services.orchestrator.orchestrator_state_restore import mark_bar_processed
from src.application.services.orchestrator.risk_brakes_guard import risk_brakes_block_reason
from src.application.services.orchestrator.session_persistence_barrier import session_persistence_blocks_trading_cycle
from src.application.services.orchestrator.settlement_logic import retry_settlement_persistence
from src.application.services.orchestrator.settlement_queue_ops import process_redis_settlement_queue
from src.application.services.orchestrator.trading_cycle_entry_guards import (
    close_expired_laya_cycle,
    closed_cycle_candles,
    commit_trading_cycle_data_signature,
    laya_cycle_entry_ready,
    mark_boundary_cycle_evaluated,
    mark_cycle_attempt_complete,
    prepare_orchestrator_run_loop,
    trading_cycle_entry_allowed,
)
from src.domain.features.feature_vector import FeatureSchemaError, FeatureVector
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models import laya_execution
from src.domain.services.laya_skip_policy import evaluate_laya_skip
from src.infrastructure.handlers.trade_handler_errors import SignalExpiredError
from src.infrastructure.telemetry.otel_tracer import flush_otlp_spans_async, trace_span
from src.presentation.terminal.log_context import bind_log_context, clear_log_context


__all__ = ("trading_cycle_entry_allowed", "prepare_orchestrator_run_loop", "run_trading_cycle_if_ready")


async def _execute_laya_cycle(orch: Any, candles: list[Any]) -> bool:
    """Calcula indicadores, consulta Laya, registra logs e envia ordem continua."""
    symbol = str(getattr(orch, "anchor", "R_10") or "R_10")
    bars_win = int(((orch.config or {}).get("laya", {}).get("indicators", {}) or {}).get("bars_window", 250) or 250)
    candles = candles[-max(51, bars_win) :]
    gran = laya_execution.laya_cycle_granularity(orch.config)
    tf = f"M{max(1, gran // 60)}"
    seconds = laya_execution.laya_entry_window_seconds(orch.config)
    window = laya_execution.LayaEntryWindow(candles[-1].epoch, seconds, gran)
    closed_at = window.closed_at
    orch._laya_veto_reason = None
    started_age = time.time() - closed_at
    if not 0 <= started_age < window.seconds:
        reason = "atraso_vela"
        orch.logger.info("SKIP | %s %s | motivo=%s", symbol, tf, reason)
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(symbol, is_execution=False, reason=reason)
        return laya_study_cycle.veto(orch, reason)
    inference_started = time.monotonic()
    snapshot = compute_indicators(candles, orch.config)
    try:
        fv = FeatureVector.from_legacy_snapshot(
            snapshot.to_dict(), strict=True, boundary_epoch=int(closed_at), feature_timestamp_epoch=float(closed_at)
        )
        decision = await orch.laya.decide(symbol, candles, fv, orch.config)
    except (FeatureSchemaError, ValueError) as exc:
        reason = "feature_schema_invalido" if isinstance(exc, FeatureSchemaError) else "inferencia_invalida"
        orch.logger.warning("SKIP | %s %s | motivo=%s | detalhe=%s", symbol, tf, reason, exc)
        return laya_study_cycle.veto(orch, reason)
    inference_seconds = time.monotonic() - inference_started
    original = decision
    decision, threshold = laya_cycle_audit.apply_demo_decision_policy(
        orch, symbol, snapshot, decision, candles[-1].epoch
    )
    if decision is None:
        reason = orch._laya_veto_reason or "politica_direcional"
        contract_observer.submit(orch, candles, fv, original, reference_veto=reason)
        return laya_study_cycle.veto(orch, reason)
    log_laya_cycle_decision(orch, snapshot, decision)
    laya_cycle_audit.record_inference(orch, decision, symbol, gran)
    orch._last_candle_close = getattr(candles[-1], "close", None)
    orch._last_atr_14 = float(getattr(snapshot, "atr_14", 0.0) or 0.0)
    balance = float(getattr(orch.state, "balance", 0.0) or 0.0)
    entry_delay = max(0.0, time.time() - closed_at)
    verdict = evaluate_laya_skip(decision, snapshot, orch.config, entry_delay_seconds=entry_delay)
    contract_observer.submit(
        orch, candles, fv, decision, reference_veto=verdict.reason if verdict.should_skip else None
    )
    if threshold is not None:
        laya_cycle_audit.log_shadow_decision(
            orch.logger,
            original,
            None if verdict.should_skip else decision,
            closed_epoch=candles[-1].epoch,
            pct_b=snapshot.bollinger_pct_b,
            period_seconds=gran,
        )
    if verdict.should_skip:
        log_laya_cycle_sizing(orch, decision, 0.0, 0.0, balance)
        orch.logger.info(
            "SKIP | %s %s | dir=%s | prob=%.2f%% | motivo=%s",
            decision.symbol,
            tf,
            decision.direction.name,
            decision.probability * 100.0,
            verdict.reason,
        )
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(str(symbol), is_execution=False, reason=verdict.reason)
        return laya_study_cycle.veto(orch, verdict.reason)
    if (mode := laya_execution.laya_execution_mode(orch.config)) == "shadow":
        if gran == 60 and symbol == "R_10":
            await m1_shadow.capture(orch, closed_at, snapshot, decision, balance)
        log_laya_cycle_sizing(orch, decision, 0.0, 0.0, balance)
        orch.logger.info("SKIP | %s %s | motivo=execucao_sombra", symbol, tf)
        return laya_study_cycle.veto(orch, "execucao_sombra")
    previous_virtual_loss = vars(orch).get("_virtual_loss_state")
    if laya_study_cycle.virtual_loss_blocks_order(orch, decision, candles[-1]):
        await laya_study_cycle.persist_virtual_loss_transition(
            orch, previous_virtual_loss, processed_epoch=candles[-1].epoch
        )
        return laya_study_cycle.veto(orch, vars(orch).get("_laya_veto_reason", "gate_virtual_2_2"))
    evidence = study_evidence(orch, decision, window)
    if evidence is None:
        orch.logger.info("SKIP | %s %s | motivo=evidencia_contratual_indisponivel", symbol, tf)
        return laya_study_cycle.veto(orch, "evidencia_contratual_indisponivel")
    budget = window.remaining(time.time())
    quote_started = time.monotonic()
    try:
        if budget <= 0:
            raise TimeoutError
        async with asyncio.timeout(budget):
            sizing = await quote_laya_sizing(
                orch,
                decision,
                mode=mode,
                probability=evidence.prob_lower,
                formal_study=evidence.study_id != "demo-live",
            )
    except (PreliminaryQuoteUnavailableError, TimeoutError) as exc:
        reason = "prazo_cotacao" if isinstance(exc, TimeoutError) else "cotacao_indisponivel"
        orch.logger.info("SKIP | %s %s | dir=%s | motivo=%s", symbol, tf, decision.direction.name, reason)
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(symbol, is_execution=False, reason=reason)
        return laya_study_cycle.veto(orch, reason)
    finally:
        laya_cycle_audit.log_cycle_timing(
            orch, symbol, closed_at, started_age, inference_seconds, time.monotonic() - quote_started, budget
        )
    if (brake_reason := risk_brakes_block_reason(orch, quote_phase="decision")) is not None:
        orch.logger.info("SKIP | %s %s | dir=%s | motivo=%s", symbol, tf, decision.direction.name, brake_reason)
        return laya_study_cycle.veto(orch, brake_reason)
    if (ev_veto := laya_cycle_audit.evaluate_enforced_demo_ev(orch, fv, decision, sizing)) is not None:
        return laya_study_cycle.veto(orch, ev_veto)
    stake = sizing.stake
    stake_pct = (stake / balance) if balance > 0.0 else 0.0
    if (inst := getattr(orch, "business_instrumentor", None)) is not None:
        edge_val = float(getattr(sizing, "edge", 0.0) or 0.0)
        if hasattr(inst, "runtime") and sizing.payout_rate > 0.0:
            inst.runtime.record_quote_payout(str(symbol), 1.0, 1.0 + float(sizing.payout_rate))
        inst.record_inference_radar(
            str(symbol),
            prob=float(decision.probability),
            metrics={"raw_prob": float(decision.probability), "calibrated_prob": evidence.prob_win, "edge": edge_val},
            margin=abs(float(decision.prob_call) - float(decision.prob_put)),
            edge=edge_val,
            conviction=float(decision.confidence),
            direction=decision.direction.name,
            stake_usd=float(stake),
        )
    log_laya_cycle_sizing(orch, decision, stake, stake_pct, balance)
    min_rate = float(orch.config.get("risk_management", {}).get("params", {}).get("min_payout_rate", 0.0) or 0.0)
    if min_rate > 0.0 and sizing.payout_rate < min_rate:
        reason = f"payout_baixo({sizing.payout_rate:.2f}<{min_rate:.2f})"
        orch.logger.info(
            "SKIP | %s %s | dir=%s | prob=%.2f%% | motivo=%s",
            decision.symbol,
            tf,
            decision.direction.name,
            decision.probability * 100.0,
            reason,
        )
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(str(symbol), is_execution=False, reason="payout_baixo")
        return laya_study_cycle.veto(orch, "payout_baixo")
    if stake <= 0.0:
        reason = "sem_edge_kelly" if sizing.edge <= 0.0 else "stake_kelly_inviavel"
        orch.logger.info(
            "SKIP | %s %s | dir=%s | prob=%.2f%% | motivo=%s | edge=%.2f%% | payout=%.2f%% | equilibrio=%.2f%%",
            decision.symbol,
            tf,
            decision.direction.name,
            decision.probability * 100.0,
            reason,
            sizing.edge * 100.0,
            sizing.payout_rate * 100.0,
            100.0 / (1.0 + sizing.payout_rate),
        )
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(str(symbol), is_execution=False, reason=reason)
        return laya_study_cycle.veto(orch, reason)
    if window.remaining(time.time()) <= 0.0:
        orch.logger.info("%s_WINDOW | janela expirada antes da ordem | epoch=%d", tf, candles[-1].epoch)
        return laya_study_cycle.veto(orch, "atraso_vela")
    if session_persistence_blocks_trading_cycle(orch):
        return laya_study_cycle.veto(orch, "persistencia_pendente")
    try:
        executed = await orch.executor.execute_laya_order(
            decision, stake, candles[-1].epoch, evidence=evidence, original=original
        )
    except SignalExpiredError as exc:
        orch.logger.info("SKIP | %s %s | motivo=%s | %s", symbol, tf, exc.reason, exc)
        if (inst := getattr(orch, "business_instrumentor", None)) is not None:
            inst.record_cycle(symbol, is_execution=False, reason=exc.reason)
        return laya_study_cycle.veto(orch, exc.reason)
    except Exception as exc:
        orch.logger.error(
            "[C%04d] EXEC_ERR | %s %s: %s", orch._active_cycle_id, decision.symbol, decision.direction.name, exc
        )
        return laya_study_cycle.veto(orch, "erro_execucao")
    return bool(executed) or laya_study_cycle.veto(orch, vars(orch).get("_laya_veto_reason") or "executor_sem_entrada")


async def run_trading_cycle_if_ready(orch: Any) -> bool:
    """Executa um ciclo contínuo de decisão Laya e compra Rise/Fall."""
    if not await retry_settlement_persistence(orch):
        if getattr(orch, "running", True):
            close_expired_laya_cycle(orch)
        return False
    await process_redis_settlement_queue(orch)
    if (
        not await laya_study_cycle.retry_virtual_loss_persistence(orch)
        or not await laya_cycle_entry_ready(orch)
        or orch.is_trading
    ):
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
        candles = closed_cycle_candles(orch, orch.anchor)
        gran = laya_execution.laya_cycle_granularity(orch.config)
        if len(candles) < 51:
            orch._cycle_block_reason = f"historico_m{gran // 60}_incompleto"
            orch.logger.debug("STRM: warmup M%d | %s | %d/51 velas fechadas", gran // 60, orch.anchor, len(candles))
            return False
        last_epoch = max(
            int(getattr(orch, "_last_processed_epoch", 0) or 0),
            int(getattr(orch, "_last_laya_candle_epoch", 0) or 0),
            int(vars(orch).get("_virtual_loss_processed_epoch", 0) or 0),
        )
        if m5_boundary_epoch(orch) != candles[-1].epoch + gran or time.time() < candles[-1].epoch + gran:
            orch._cycle_block_reason = f"vela_m{gran // 60}_ausente"
            orch.logger.debug("M%d_WINDOW | aguardando a vela recem-fechada | epoch=%d", gran // 60, candles[-1].epoch)
            return False
        if candles[-1].epoch <= last_epoch:
            orch._cycle_block_reason = "fronteira_avaliada"
            return False
        orch._cycle_seq += 1
        orch._active_cycle_id = orch._cycle_seq
        bind_log_context(cycle_id=orch._active_cycle_id, symbol=orch.anchor)
        mark_boundary_cycle_evaluated(orch)
        attrs = {
            "cycle_id": orch._active_cycle_id,
            "symbol": orch.anchor,
            "period_seconds": gran,
            "candle_epoch": candles[-1].epoch,
        }
        with trace_span("aether.trading_cycle", attributes=attrs, new_root=True):
            orch._laya_veto_reason = "persistencia_virtual_pendente"
            previous_virtual_loss = vars(orch).get("_virtual_loss_state")
            laya_study_cycle.settle_pending_virtual_loss(orch, candles[-1])
            if await laya_study_cycle.persist_virtual_loss_transition(orch, previous_virtual_loss):
                executed = await _execute_laya_cycle(orch, candles)
        if not executed:
            record_study_cycle(orch, candles[-1].epoch + gran, "skipped", reason=orch._laya_veto_reason)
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
                orch.logger.info("WATCHDOG: avaliações M%d retomadas", gran // 60)
            await flush_otlp_spans_async()
