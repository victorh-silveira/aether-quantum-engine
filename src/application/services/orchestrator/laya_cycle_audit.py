"""Telemetria de comparação para decisões demo."""

from src.application.services.orchestrator.cycle_indicators_logger import log_laya_cycle_decision
from src.domain.models.laya_execution import laya_cycle_granularity
from src.domain.risk.laya_edge import has_positive_edge
from src.domain.services.laya_bollinger_policy import bollinger_consensus
from src.infrastructure.telemetry.otel_tracer import current_trace_id


REFERENCE_PAYOUT = 0.78


def log_cycle_timing(orch, symbol, closed_at, started_age, inference_seconds, quote_seconds, budget):
    """Separa a idade da vela do tempo medido de inferência e cotação."""
    gran = laya_cycle_granularity(getattr(orch, "config", None) or {})
    tf = f"M{max(1, gran // 60)}"
    settlement_at = vars(orch).get("_last_official_settle_at", 0.0)
    settlement_offset = f"{settlement_at - closed_at:.2f}s" if settlement_at >= closed_at else "n/d"
    orch.logger.debug(
        "%s_TIMING | %s | epoch=%d | idade_inicio=%.2fs | liquidacao_apos_fechamento=%s | "
        "indicadores_inferencia=%.2fs | cotacao=%.2fs | orcamento=%.2fs",
        tf,
        symbol,
        closed_at - gran,
        started_age,
        settlement_offset,
        inference_seconds,
        quote_seconds,
        max(0.0, budget),
    )


def log_shadow_decision(logger, original, selected, *, closed_epoch, pct_b, period_seconds):
    """Registra as três variantes com payout de referência e a identidade da vela."""
    edge = selected is not None and has_positive_edge(selected.probability, REFERENCE_PAYOUT)
    logger.info(
        "LAYA_SHADOW | %s M%d | epoch=%d | laya=%s | consenso=%s | com_edge=%s | payout_ref=%.2f | BB%%B=%.2f",
        original.symbol,
        period_seconds // 60,
        closed_epoch,
        original.direction.name,
        selected.direction.name if selected is not None else "SKIP",
        selected.direction.name if edge else "SKIP",
        REFERENCE_PAYOUT,
        pct_b,
    )


def apply_demo_decision_policy(orch, symbol, snapshot, decision, closed_epoch):
    """Aplica consenso Bollinger ou ajustes experimentais de direcao em modo demo."""
    original = decision
    period_seconds = laya_cycle_granularity(orch.config)
    demo = orch.config.get("trading", {}).get("mode") == "demo"
    threshold = orch.config.get("laya", {}).get("bollinger_consensus_demo_x") if demo else None
    if threshold is not None:
        veto_lower = orch.config["laya"].get("bollinger_veto_lower_inversion_demo") is True
        selected, reason = bollinger_consensus(
            decision, snapshot.bollinger_pct_b, float(threshold), veto_lower_inversion=veto_lower
        )
        orch.logger.info(
            "LAYA_BB | %s M%d | lado_laya=%s | margem=%.2fpp | BB%%B=%.2f | escolha=%s | motivo=%s",
            symbol,
            period_seconds // 60,
            decision.direction.name,
            decision.margin_pp,
            snapshot.bollinger_pct_b,
            selected.direction.name if selected else "SKIP",
            reason,
        )
        if selected is None:
            orch._laya_veto_reason = reason
            log_shadow_decision(
                orch.logger,
                original,
                None,
                closed_epoch=closed_epoch,
                pct_b=snapshot.bollinger_pct_b,
                period_seconds=period_seconds,
            )
            log_laya_cycle_decision(orch, snapshot, decision)
            orch.logger.info("SKIP | %s %s | motivo=%s", symbol, f"M{period_seconds // 60}", reason)
            if (inst := getattr(orch, "business_instrumentor", None)) is not None:
                inst.record_cycle(symbol, is_execution=False, reason=reason)
            return None, threshold
        return selected, threshold
    if demo and orch.config.get("laya", {}).get("invert_direction_demo") is True:
        decision = original.inverted()
        orch.logger.info(
            "LAYA_DEMO_INVERT | %s %s | modelo=%s | ordem=%s | escore=%.2f%%",
            symbol,
            f"M{period_seconds // 60}",
            original.direction.name,
            decision.direction.name,
            decision.probability * 100.0,
        )
    if demo:
        config = orch.config.get("laya", {})
        margin = float(config.get("minority_margin_demo_pp", 0.0))
        bollinger = config.get("minority_bollinger_demo_max")
        if bollinger is not None:
            src = decision
            limit = float(bollinger)
            if snapshot.bollinger_pct_b <= limit:
                decision = src.with_minority_margin(margin) if margin > 0 else src.minority()
            orch.logger.info(
                "LAYA_DEMO_BOLLINGER | %s M%d | BB%%B=%.2f | limite=%.2f | margem=%.2fpp | margem_minima=%.2fpp | modelo=%s | ordem=%s | prob=%.2f%%",
                symbol,
                period_seconds // 60,
                snapshot.bollinger_pct_b,
                limit,
                src.margin_pp,
                margin,
                src.direction.name,
                decision.direction.name,
                decision.probability * 100.0,
            )
        elif margin > 0:
            src = decision
            decision = src.with_minority_margin(margin)
            if decision is not src:
                orch.logger.info(
                    "LAYA_DEMO_MINORITY | %s M%d | modelo=%s | ordem=%s | margem=%.2fpp | limite=%.2fpp | prob=%.2f%%",
                    symbol,
                    period_seconds // 60,
                    src.direction.name,
                    decision.direction.name,
                    src.margin_pp,
                    margin,
                    decision.probability * 100.0,
                )
    return decision, threshold


def record_inference(orch, decision, symbol, gran):
    """Registra a inferência antes dos filtros e da simulação."""
    if (inst := getattr(orch, "business_instrumentor", None)) is not None:
        if hasattr(inst, "runtime"):
            inst.runtime.record_laya_inference(
                decision.latency_ms,
                tokens=int(getattr(orch.laya, "last_context_tokens", 0) or 0),
                dropped=int(getattr(orch.laya, "last_context_dropped", 0) or 0),
                trace_id=current_trace_id(),
                period_seconds=gran,
            )
        inst.record_inference_radar(
            str(symbol),
            prob=float(decision.probability),
            metrics={"raw_prob": float(decision.probability)},
            margin=abs(float(decision.prob_call) - float(decision.prob_put)),
            edge=0.0,
            conviction=float(decision.confidence),
            direction=decision.direction.name,
            stake_usd=0.0,
        )
