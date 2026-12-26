"""Logica de liquidacao e pos-processamento de contratos no modo Laya continuo."""

from __future__ import annotations

import time
from typing import Any

from src.application.services.log_dedupe import log_warning_if_changed
from src.application.services.orchestrator.orchestrator_atomic_state import orchestrator_atomic_state_context
from src.application.services.orchestrator.result_utils import api_settlement_label
from src.application.services.orchestrator.settlement_audit import record_settlement_audit
from src.application.services.orchestrator.settlement_helpers import (
    confirmed_contract_outcome,
    emit_contract_settlement_log as _emit_contract_settlement_log,
    log_cluster_summary,
    process_settlement_outcome as _process_contract_outcome,
    settlement_lock,
    settlement_seen,
)
from src.application.services.orchestrator.settlement_outcome import (
    check_session_limits_before_post_settlement,
    sync_state_manager_session,
)
from src.application.services.orchestrator.settlement_queue_ops import push_to_redis_priority_queue
from src.domain.models.laya_execution import laya_cycle_granularity
from src.domain.services.virtual_loss_gate import VirtualLossState
from src.presentation.terminal.log_context import bind_log_context, get_log_context, restore_log_context


_sync_state_manager_session = sync_state_manager_session

__all__ = (
    "check_session_limits_before_post_settlement",
    "log_cluster_summary",
    "process_contract_settlement",
    "process_late_settlement_from_payload",
    "retry_settlement_persistence",
)


def _format_settlement_line(orch: Any, c_id: int, outcome: str, profit: float, sym: str, direction: str) -> str:
    """Formata linha padronizada de liquidacao para o log do motor."""
    pnl = float(getattr(orch.risk_manager, "total_session_profit", 0.0) or 0.0)
    bal = float(getattr(orch.state, "balance", 0.0) or 0.0)
    return (
        f"SETTLE | {sym} {direction} | {outcome} pnl={profit:+.2f} | sessao={pnl:+.2f} | banca=${bal:.2f} | cid={c_id}"
    )


async def _complete_settlement(
    orch: Any, payload: dict, contract: Any, c_id: int, profit: float, *, late: bool = False
) -> None:
    """Aplica a liquidação e persiste saldo e risco sob o lock de estado."""
    sym = str(
        getattr(contract, "symbol", None)
        or orch.risk_manager.contract_to_symbol.get(c_id)
        or payload.get("underlying")
        or "R_10"
    )
    dir_obj = getattr(contract, "direction", None)
    direction = dir_obj.name if dir_obj is not None else "CALL"
    outcome = api_settlement_label((payload.get("status") or "").strip(), profit)
    contract_cycle = int(orch._contract_cycle.get(c_id, 0) or getattr(orch, "_last_result_cycle_id", 0) or 0)
    _process_contract_outcome(orch, payload, contract, c_id, profit, audit_direction=direction)
    vars(orch).setdefault("_settlement_persistence_pending", set()).add(c_id)
    orch._last_official_settle_at = time.time()
    line = _format_settlement_line(orch, c_id, outcome, profit, sym, direction)
    if late:
        line = f"{line} (late)"
    _emit_contract_settlement_log(orch, line, c_id=c_id, sym=sym, cycle_id=contract_cycle or None)
    sync_state_manager_session(orch, 0.0, increment_trades=True)
    vl_cfg = (getattr(orch, "config", None) or {}).get("laya", {}).get("virtual_loss", {})
    if isinstance(vl_cfg, dict) and vl_cfg.get("enabled", False) and vl_cfg.get("reset_on_demo_settle", True):
        orch._virtual_loss_state = VirtualLossState(
            period_seconds=laya_cycle_granularity(getattr(orch, "config", None) or {})
        )
    if contract is not None:
        await record_settlement_audit(orch, payload, contract, sym)
    await _persist_applied_settlements(orch)


async def process_late_settlement_from_payload(orch: Any, poc: dict) -> None:
    """Liquida contrato ausente de active_contracts mas rastreado em risco."""
    if not confirmed_contract_outcome(poc):
        return
    c_id = poc.get("contract_id")
    if c_id is None:
        return
    await _apply_confirmed_settlement(orch, poc, int(c_id))


async def _persist_applied_settlements(orch: Any) -> None:
    """Persiste liquidações aplicadas sob os locks de estado e liquidação."""
    pending = orch._settlement_persistence_pending
    await orch._persist_full_state_unlocked()
    for contract_id in pending:
        settlement_seen(orch).add(contract_id)
        _release_reconciled_contract(orch, contract_id)
        vars(orch).get("_settlement_pending_log_at", {}).pop(contract_id, None)
    pending.clear()


async def retry_settlement_persistence(orch: Any) -> bool:
    """Retenta somente o snapshot pendente e indica se a entrada pode prosseguir."""
    if not vars(orch).get("_settlement_persistence_pending"):
        return True
    if vars(orch).get("_session_persistence_write_active"):
        return False
    try:
        async with settlement_lock(orch):
            if vars(orch).get("_settlement_persistence_pending"):
                async with orchestrator_atomic_state_context(orch):
                    await _persist_applied_settlements(orch)
    except Exception as exc:
        log_warning_if_changed(
            orch,
            orch.logger,
            "settle_persistence_pending",
            type(exc).__name__,
            "SETTLE: persistência pendente após tentativa de recuperação | erro=%s",
            type(exc).__name__,
        )
        return False
    return True


async def _apply_confirmed_settlement(orch: Any, payload: dict, c_id: int) -> None:
    """Serializa confirmação, persistência e liberação do próximo ciclo."""
    async with settlement_lock(orch):
        if c_id in settlement_seen(orch):
            return
        orch._session_persistence_write_active = True
        try:
            async with orchestrator_atomic_state_context(orch):
                if c_id in vars(orch).get("_settlement_persistence_pending", ()):
                    await _persist_applied_settlements(orch)
                else:
                    contract = await orch.state.finalize_contract(c_id)
                    tracked = (
                        c_id in orch.risk_manager.contract_to_symbol or c_id in orch.risk_manager.active_contract_ids
                    )
                    if contract is None and not tracked:
                        return
                    await _complete_settlement(
                        orch, payload, contract, c_id, float(payload.get("profit", 0.0)), late=contract is None
                    )
        finally:
            orch._session_persistence_write_active = False
        if getattr(orch, "running", False) and not orch.state.active_contracts:
            orch.schedule_trading_cycle_after_settlement()


def maybe_log_exec_spot(orch: Any, c_id: int, poc: dict) -> None:
    """Registra EXEC_SPOT real assim que proposal_open_contract traz entry_spot."""
    pending = vars(orch).get("_pending_exec_spot")
    if not isinstance(pending, dict) or c_id not in pending:
        return
    raw_spot = poc.get("entry_spot") if poc.get("entry_spot") is not None else poc.get("entry_tick")
    if raw_spot is None:
        return
    item = pending.pop(c_id)
    symbol, direction_name, close_t = item[0], item[1], item[2]
    prop_spot = item[3] if len(item) > 3 else None
    trace_id = item[4] if len(item) > 4 else ""
    prop_txt = f"{float(prop_spot):.4f}" if prop_spot is not None else "n/a"
    spot = float(raw_spot)
    prev_cid, prev_sym = get_log_context()
    cid = int(getattr(orch, "_contract_cycle", {}).get(c_id, 0) or getattr(orch, "_last_result_cycle_id", 0) or 0)
    bind_log_context(cycle_id=cid, symbol=symbol, trace_id=str(trace_id) if trace_id else None)
    try:
        orch.logger.info(
            "EXEC_SPOT | %s %s | close_t=%.4f | prop_spot=%s | entry_spot=%.4f | diff=%+.4f",
            symbol,
            direction_name,
            close_t,
            prop_txt,
            spot,
            spot - close_t,
        )
    finally:
        restore_log_context(prev_cid, prev_sym)


async def process_contract_settlement(orch: Any, data: dict) -> None:
    """Lida com mensagem proposal_open_contract liquidada e atualiza estado."""
    if "proposal_open_contract" not in data:
        return
    c = data["proposal_open_contract"]
    raw_id = c.get("contract_id")
    if raw_id is not None:
        maybe_log_exec_spot(orch, int(raw_id), c)
    if not confirmed_contract_outcome(c):
        return
    c_id = c.get("contract_id")
    if c_id is None:
        return
    c_id = int(c_id)
    if not orch.ws.is_running:
        log_warning_if_changed(
            orch,
            orch.logger,
            f"settle_broker_offline:{c_id}",
            "offline",
            "SETTLE.settle_broker: Broker offline. Enfileirando contrato %d no Redis.",
            c_id,
        )
        await push_to_redis_priority_queue(orch, data)
        return
    await _apply_confirmed_settlement(orch, c, c_id)


def _release_reconciled_contract(orch: Any, contract_id: int) -> None:
    """Remove pendência atribuída ao contrato oficialmente liquidado."""
    pending = vars(orch).get("_reconciliation_contract_ids", set())
    if contract_id in pending:
        pending.discard(contract_id)
        if not pending and not getattr(orch, "_reconciliation_active", False):
            orch._reconciliation_pending = False
