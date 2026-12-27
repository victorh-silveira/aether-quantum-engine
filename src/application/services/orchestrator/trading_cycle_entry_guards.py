"""Guardas de sincronia e cadencia M5 para operacao continua sem vetos ou skips."""

from __future__ import annotations

import time
from typing import Any

from src.application.services.orchestrator.api_maintenance_guard import api_maintenance_blocks_trading_cycle
from src.application.services.orchestrator.laya_study_cycle import record_study_cycle
from src.application.services.orchestrator.orchestrator_data_signature import (
    get_data_state_signature,
    m5_boundary_epoch,
    resolve_signature_boundary_seconds,
)
from src.application.services.orchestrator.purchase_intent import pending_purchase_blocks_cycle
from src.application.services.orchestrator.risk_brakes_guard import (
    refresh_kill_switch_state,
    risk_brakes_block_reason,
)
from src.application.services.orchestrator.session_persistence_barrier import session_persistence_blocks_trading_cycle
from src.domain.models.laya_execution import laya_cycle_granularity, laya_entry_window_seconds
from src.presentation.terminal.log_context import bind_log_context, get_log_context, restore_log_context


def prepare_orchestrator_run_loop(orch: Any) -> None:
    """Inicializa o loop contínuo após conexão e sincronia de velas."""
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
    gran = laya_cycle_granularity(getattr(orch, "config", None) or {})
    orch.logger.info(
        "INIT: Laya System 1 ativo | simbolo=%s | timeframe=M%d (%ds) | skip_policy=%s | corte=%.2f%% | invert_demo=%s | minoria_demo=%.2fpp | bollinger_demo=%s | consenso_bb_demo=%s",
        orch.anchor,
        gran // 60,
        gran,
        "ativo" if skip_policy.get("enabled", False) else "desativado",
        float(skip_policy.get("min_probability", 0.0) or 0.0) * 100.0,
        bool(laya.get("invert_direction_demo", False)),
        float(laya.get("minority_margin_demo_pp", 0.0)),
        laya.get("minority_bollinger_demo_max"),
        laya.get("bollinger_consensus_demo_x") if orch.config.get("trading", {}).get("mode") == "demo" else None,
    )


def cycle_cadence_seconds(orch: Any) -> int:
    """Retorna granularidade do ciclo M5 (300s) a partir da configuracao."""
    return int(resolve_signature_boundary_seconds(orch))


def closed_cycle_candles(orch: Any, symbol: str) -> list[Any]:
    """Extrai a sequência contígua mais recente de velas fechadas."""
    period = laya_cycle_granularity(getattr(orch, "config", None) or {})
    candles = list(orch.stream.get_closed_candles(symbol, period))
    for index in range(len(candles) - 1, 0, -1):
        if candles[index].epoch - candles[index - 1].epoch != period:
            return candles[index:]
    return candles


def mark_cycle_attempt_complete(orch: Any) -> None:
    """Atualiza timestamp da ultima tentativa de ciclo concluida."""
    orch._last_cluster_cycle_end = time.time()


def mark_boundary_cycle_evaluated(orch: Any) -> None:
    """Registra epoch de fronteira M5 avaliado para evitar reentrada na mesma vela."""
    orch._last_evaluated_boundary_epoch = m5_boundary_epoch(orch)


def close_expired_laya_cycle(orch: Any) -> bool:
    """Fecha uma janela vencida uma única vez sem tentar inferência ou compra."""
    boundary = m5_boundary_epoch(orch)
    if boundary <= 0 or time.time() - boundary < laya_entry_window_seconds(orch.config):
        return False
    if not getattr(orch, "is_trading", False) and getattr(orch, "_last_evaluated_boundary_epoch", 0) != boundary:
        orch._last_evaluated_boundary_epoch = boundary
        reason = risk_brakes_block_reason(orch, quote_phase="pre_quote") or "atraso_vela"
        prev_cid, prev_sym = get_log_context()
        bind_log_context(cycle_id=int(orch.__dict__.get("_active_cycle_id", 0) or 0), symbol=str(orch.anchor))
        try:
            orch.logger.info(
                "SKIP | %s | epoch=%s | motivo=%s", orch.anchor, boundary - cycle_cadence_seconds(orch), reason
            )
        finally:
            restore_log_context(prev_cid, prev_sym)
        record_study_cycle(orch, boundary, "skipped", reason=reason)
    return True


def commit_trading_cycle_data_signature(orch: Any) -> None:
    """Grava assinatura M5 corrente apos conclusao do ciclo."""
    sig = get_data_state_signature(orch)
    if sig:
        orch.last_data_signature = sig


def check_and_clear_boundary_cooldown(orch: Any) -> bool:
    """Limpa cooldown residual caso exista."""
    cooldown = float(getattr(orch, "_cooldown_until", 0.0) or 0.0)
    if cooldown > 0.0 and time.time() >= cooldown:
        orch._cooldown_until = 0.0
        return True
    return False


def trading_cycle_block_reason(orch: Any) -> str | None:
    """Identifica o motivo que impede uma nova avaliação M5."""
    if not getattr(orch, "running", True):
        return "motor_parado"
    if getattr(orch, "is_trading", False):
        return "ciclo_em_andamento"
    if getattr(orch, "_reconciliation_pending", False):
        return "reconciliation_pending"
    brake_reason = risk_brakes_block_reason(orch, quote_phase="pre_quote")
    if brake_reason is not None:
        return brake_reason
    if api_maintenance_blocks_trading_cycle(orch):
        return "manutencao"
    if session_persistence_blocks_trading_cycle(orch):
        return "persistencia_pendente"
    if getattr(orch.state, "active_contracts", None):
        return "contrato_ativo"
    boundary = m5_boundary_epoch(orch)
    if int(getattr(orch, "_last_evaluated_boundary_epoch", 0) or 0) == boundary:
        return "fronteira_avaliada"
    sig = get_data_state_signature(orch)
    return "fronteira_avaliada" if sig and sig == getattr(orch, "last_data_signature", "") else None


def trading_cycle_entry_allowed(orch: Any) -> bool:
    """Libera entrada quando nenhuma guarda está ativa."""
    orch._cycle_block_reason = trading_cycle_block_reason(orch)
    return orch._cycle_block_reason is None


async def laya_cycle_entry_ready(orch: Any) -> bool:
    """Reconcilia compras persistidas e aplica as guardas sem consumir o sinal."""
    await refresh_kill_switch_state(orch)
    if close_expired_laya_cycle(orch):
        return False
    if not trading_cycle_entry_allowed(orch):
        return False
    if await pending_purchase_blocks_cycle(orch):
        orch._cycle_block_reason = "compra_incerta"
        return False
    return not close_expired_laya_cycle(orch) and trading_cycle_entry_allowed(orch)
