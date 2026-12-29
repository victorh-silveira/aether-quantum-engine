"""Eventos do estudo e autorização de uma decisão Laya para uma fronteira M1."""

import json
import time
from typing import Any

from src.application.services.orchestrator.engine_supervisor import spawn_background
from src.application.services.orchestrator.orchestrator_persistence import save_full_state
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.laya_execution import (
    LayaEntryWindow,
    laya_contract_duration_seconds,
    laya_cycle_granularity,
    laya_execution_mode,
)
from src.domain.services.virtual_loss_gate import (
    VirtualLossState,
    VirtualPendingDecision,
    settle_virtual_decision,
    should_trade_demo,
)
from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence, laya_study_evidence, laya_study_id


def study_evidence(orch: Any, decision: LayaDecision, window: LayaEntryWindow) -> LayaStudyEvidence | None:
    """Resolve o manifesto congelado ou a conta demo USD verificada dentro da janela."""
    mode = laya_execution_mode(orch.config)
    if window.remaining(time.time()) <= 0.0 or not decision.signal_signature:
        return None
    manifest_path = orch.config.get("laya", {}).get("study_manifest")
    if manifest_path:
        return laya_study_evidence(
            manifest_path, mode, decision, window, duration_seconds=laya_contract_duration_seconds(orch.config)
        )
    if mode == "demo_probe":
        demo_account = str(getattr(getattr(orch, "trade_handler", None), "laya_demo_account_id", "") or "")
        raw_syms = list(orch.config.get("symbols") or [])
        anchor = orch.config.get("anchor")
        if anchor:
            raw_syms.append(anchor)
        allowed = {str(s).strip() for s in raw_syms if str(s).strip()} or {"R_10"}
        if demo_account and decision.symbol in allowed:
            return LayaStudyEvidence("demo-live", demo_account, decision.model_version, "demo_probe")
    return None


def veto(orch: Any, reason: str) -> bool:
    """Registra a causa normalizada no ciclo atual e devolve o veto."""
    orch._laya_veto_reason = reason
    return False


def record_study_cycle(
    orch: Any,
    epoch: int,
    status: str,
    contract_id: int | None = None,
    *,
    recovered: bool = False,
    study_id: str | None = None,
    signal_period_seconds: int | None = None,
    duration_seconds: int | None = None,
    reason: str | None = None,
) -> None:
    """Registra o desfecho de compra do ciclo, inclusive pausas operacionais."""
    if laya_execution_mode(orch.config) == "shadow" and not recovered:
        return
    observer = vars(orch).get("_contract_observer")
    if observer is not None and contract_id and study_id == "demo-live":
        spawn_background(orch, observer.bind(epoch, contract_id), name="shadow-link")
    if not recovered and epoch <= getattr(orch, "_laya_study_logged_epoch", 0):
        return
    if observer is not None and status in {"skipped", "pending"} and study_id in {None, "demo-live"}:
        spawn_background(orch, observer.record_demo_cycle(epoch, status, reason), name="shadow-demo-cycle")
    period = laya_cycle_granularity(orch.config) if signal_period_seconds is None else signal_period_seconds
    duration = laya_contract_duration_seconds(orch.config) if duration_seconds is None else duration_seconds
    identity = study_id or laya_study_id(
        orch.config.get("laya", {}).get("study_manifest"),
        epoch,
        signal_period_seconds=period,
        duration_seconds=duration,
    )
    if not identity:
        return
    if not recovered:
        orch._laya_study_logged_epoch = epoch
    event = {
        "epoch": epoch,
        "status": status,
        "contract_id": contract_id,
        "study_id": identity,
        "laya_signal_period_seconds": period,
        "laya_contract_duration_seconds": duration,
    }
    orch.logger.info("LAYA_STUDY | %s", json.dumps(event, sort_keys=True, separators=(",", ":")))


def settle_pending_virtual_loss(orch: Any, candle: Any) -> None:
    """Liquida a decisão virtual pelo fechamento exato antes de avaliar o ciclo."""
    vl_cfg = (getattr(orch, "config", None) or {}).get("laya", {}).get("virtual_loss", {})
    if not isinstance(vl_cfg, dict) or not vl_cfg.get("enabled", False):
        return
    gran = laya_cycle_granularity(getattr(orch, "config", None) or {})
    state = _virtual_loss_state(orch, gran)
    mode = str(vl_cfg.get("mode", "consecutive") or "consecutive")
    threshold = int(vl_cfg.get("threshold", 4) or 4)
    prev_dir = state.pending.direction.name if state.pending is not None else ""
    if state.pending is not None:
        target_epoch = state.pending.epoch + gran
        if int(candle.epoch) > target_epoch:
            history = orch.stream.get_closed_candles(orch.anchor, gran)
            candle = next((bar for bar in history if int(bar.epoch) == target_epoch), candle)
    next_state, outcome = settle_virtual_decision(
        state, int(candle.epoch), float(candle.close), mode=mode, granularity=gran
    )
    if outcome is None:
        return
    orch._virtual_loss_state = next_state
    if outcome == "GAP":
        orch.logger.info("VIRTUAL_SETTLE | %s | motivo=vela_alvo_ausente", getattr(orch, "anchor", "R_10"))
    else:
        orch.logger.info(
            "VIRTUAL_SETTLE | %s %s | %s | losses=%d/%d | close=%.2f",
            getattr(orch, "anchor", "R_10"),
            prev_dir,
            outcome,
            next_state.losses,
            threshold,
            float(candle.close),
        )


def _virtual_loss_state(orch: Any, granularity: int) -> VirtualLossState:
    """Obtém a sequência virtual correspondente ao período do ciclo."""
    state = getattr(orch, "_virtual_loss_state", None)
    if isinstance(state, VirtualLossState) and state.period_seconds == granularity:
        return state
    return VirtualLossState(period_seconds=granularity)


async def persist_virtual_loss_transition(orch: Any, previous: Any, *, processed_epoch: int | None = None) -> bool:
    """Grava a transição virtual e o epoch consumido no mesmo snapshot."""
    if previous == getattr(orch, "_virtual_loss_state", None):
        return True
    if processed_epoch is not None:
        orch._virtual_loss_processed_epoch = processed_epoch
    orch._virtual_loss_persistence_pending = True
    return await retry_virtual_loss_persistence(orch)


async def retry_virtual_loss_persistence(orch: Any) -> bool:
    """Mantém compras bloqueadas até confirmar o snapshot da transição virtual."""
    if not vars(orch).get("_virtual_loss_persistence_pending"):
        return True
    if vars(orch).get("state_store") is None:
        orch._virtual_loss_persistence_pending = False
        return True
    try:
        await save_full_state(orch, raise_on_timeout=True)
    except Exception as exc:
        orch.logger.warning("VIRTUAL_SETTLE | motivo=persistencia_pendente | erro=%s", type(exc).__name__)
        return False
    orch._virtual_loss_persistence_pending = False
    return True


def virtual_loss_blocks_order(orch: Any, decision: LayaDecision, candle: Any) -> bool:
    """Registra decisao em sombra e bloqueia envio real ate atingir N losses virtuais."""
    vl_cfg = (getattr(orch, "config", None) or {}).get("laya", {}).get("virtual_loss", {})
    if not isinstance(vl_cfg, dict) or not vl_cfg.get("enabled", False):
        return False
    gran = laya_cycle_granularity(getattr(orch, "config", None) or {})
    state = _virtual_loss_state(orch, gran)
    threshold = int(vl_cfg.get("threshold", 4) or 4)
    if should_trade_demo(state.losses, threshold):
        orch.logger.info(
            "VIRTUAL_GATE | %s | losses=%d/%d | epoch=%d", decision.symbol, state.losses, threshold, candle.epoch
        )
        demo_min_prob = float(vl_cfg.get("demo_min_probability", 0.0) or 0.0)
        if demo_min_prob > 0.0 and float(decision.probability) < demo_min_prob:
            tf = f"M{max(1, gran // 60)}"
            orch.logger.info(
                "SKIP | %s %s | dir=%s | prob=%.2f%% | motivo=demo_corte_leve(%.2f%%<%.2f%%)",
                decision.symbol,
                tf,
                decision.direction.name,
                decision.probability * 100.0,
                decision.probability * 100.0,
                demo_min_prob * 100.0,
            )
            veto(orch, "demo_corte_leve")
            if (inst := getattr(orch, "business_instrumentor", None)) is not None:
                inst.record_cycle(decision.symbol, is_execution=False, reason="demo_corte_leve")
            return True
        return False
    orch._virtual_loss_state = VirtualLossState(
        losses=state.losses,
        pending=VirtualPendingDecision(int(candle.epoch), decision.direction, float(candle.close)),
        period_seconds=gran,
    )
    orch.logger.info(
        "VIRTUAL_SHADOW | %s %s | losses=%d/%d | close=%.2f",
        decision.symbol,
        decision.direction.name,
        state.losses,
        threshold,
        float(candle.close),
    )
    veto(orch, "gate_virtual_2_2")
    if (inst := getattr(orch, "business_instrumentor", None)) is not None:
        inst.record_cycle(decision.symbol, is_execution=False, reason="gate_virtual_2_2")
    return True
