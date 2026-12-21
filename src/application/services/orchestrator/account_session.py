"""Continuidade financeira da conta entre processos e sessões explícitas."""

from __future__ import annotations

import json
import os
import re
from copy import copy
from typing import Any

from src.application.services.orchestrator.orchestrator_atomic_state import orchestrator_atomic_state_context
from src.application.services.orchestrator.session_persistence_barrier import session_persistence_blocks_trading_cycle
from src.application.services.orchestrator.settlement_helpers import fetch_portfolio
from src.domain.models.laya_execution import laya_cycle_granularity
from src.domain.models.trade import Contract, TradeDirection, TradeStatus
from src.domain.services.virtual_loss_gate import VirtualLossState


def _sync_business_metrics(
    orch: Any,
    start_balance: float,
    target_win: float,
    balance: float,
    total_pnl: float,
) -> None:
    """Sincroniza banca, meta e PnL no instrumentador Prometheus."""
    bm = vars(orch).get("business_metrics")
    if bm is None:
        return
    bm.set_session_targets(start_balance, target_win)
    bm._total_pnl = float(total_pnl)
    bm.update_balance(balance)


def bind_account(orch: Any, account_id: str) -> None:
    """Seleciona a conta antes da primeira leitura de estado persistido."""
    store = vars(orch).get("state_store")
    if hasattr(type(store), "bind_account"):
        store.bind_account(account_id)
        orch._session_commands = []


def resume_snapshot(orch: Any, snapshot: dict[str, Any]) -> None:
    """Restaura a sessão sem reiniciar o Recovery ou perder contratos ativos."""
    risk = orch.risk_manager
    orch._session_commands = list(snapshot.get("session_commands", []))
    if risk.initial_bankroll <= 0:
        raise ValueError("Snapshot sem referência financeira válida")
    orch._session_targets_bootstrapped = True
    orch.state_mgr.state.realized_session_pnl = risk.total_session_profit
    params = (getattr(orch, "config", None) or {}).get("risk_management", {}).get("params", {})
    stop_win_pct = max(0.0, float(params.get("stop_win_pct", 0.0) or 0.0))
    start_balance = float(risk.initial_bankroll)
    target_win = round(start_balance * stop_win_pct, 2) if stop_win_pct > 0.0 else 0.0
    _sync_business_metrics(
        orch,
        start_balance,
        target_win,
        float(snapshot.get("balance", start_balance)),
        total_pnl=float(risk.total_session_profit),
    )
    gate = vars(orch).get("_virtual_loss_state", VirtualLossState())
    orch.logger.info(
        "VIRTUAL_RESTORE | losses=%d | epoch=%d", gate.losses, vars(orch).get("_virtual_loss_processed_epoch", 0)
    )
    for key, row in snapshot.get("active_contracts", {}).items():
        data = dict(row, status=TradeStatus[row["status"]], direction=TradeDirection[row["direction"]])
        contract = Contract(**data)
        if int(key) != contract.contract_id:
            raise ValueError("Contrato inconsistente na sessão")
        orch.state.active_contracts[int(key)] = contract
        risk.register_open_contract(int(key), contract.symbol, contract.stake)
        orch.state.balance = float(snapshot["balance"])
        orch.state.is_trading = True


async def start_requested_session(orch: Any) -> None:
    """Exige comando único, carteira vazia e conciliação antes da troca."""
    command = os.getenv("AETHER_NEW_SESSION", "").strip()
    if not command or command in vars(orch).get("_session_commands", []):
        return
    if "_session_commands" not in vars(orch) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", command):
        raise ValueError("Nova sessão exige Redis por conta e identificador válido")
    async with orchestrator_atomic_state_context(orch):
        if (
            orch.trading_transport != "ws"
            or orch.state.active_contracts
            or orch.risk_manager.active_contract_ids
            or vars(orch).get("_reconciliation_pending")
            or session_persistence_blocks_trading_cycle(orch)
            or await orch.state_store.purchase_pending(orch.deriv_account_id)
            or await fetch_portfolio(orch.ws, timeout=5)
        ):
            raise RuntimeError("Nova sessão bloqueada até conciliação. Retome sem AETHER_NEW_SESSION.")
        await _rotate(orch, command)


async def _rotate(orch: Any, command: str) -> None:
    """Arquiva antes de trocar e só publica o novo estado após a confirmação."""
    store = orch.state_store
    balance = float(orch.state.balance)
    previous = {"risk": orch.risk_manager.get_state(), "balance": balance}
    await store.set_string(f"session:archive:{command}", json.dumps(previous, allow_nan=False))
    risk = copy(orch.risk_manager)
    risk.reset_session(balance)
    gate = VirtualLossState(period_seconds=laya_cycle_granularity(orch.config))
    commands = [*orch._session_commands, command]
    target = round(balance * orch.config.get("risk_management", {}).get("params", {}).get("stop_win_pct", 0), 2)
    snapshot = {
        "balance": balance,
        "active_contracts": {},
        "is_trading": False,
        "risk": risk.get_state(),
        "total_session_profit": 0,
        "virtual_loss": gate.to_dict(),
        "virtual_loss_processed_epoch": 0,
        "session_commands": commands,
    }
    await store.save_state_bundle(
        snapshot=snapshot,
        session={
            "initial_balance": balance,
            "current_balance": balance,
            "daily_stop_win_target": target,
            "total_trades_today": 0,
            "stop_win_triggered": False,
        },
        session_start_balance=balance,
        session_target_win=target,
    )
    orch.risk_manager.reset_session(balance)
    orch.state_mgr.reset_session_metrics(balance, target)
    _sync_business_metrics(orch, balance, target, balance, total_pnl=0.0)
    orch._virtual_loss_state = gate
    orch._virtual_loss_processed_epoch = 0
    orch._session_commands = commands
    orch._session_targets_bootstrapped = True
    orch.logger.info("SESSAO | Nova sessão explícita | banca inicial=$%.2f", balance)
