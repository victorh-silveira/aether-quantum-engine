"""Integracao dos freios puros de risco de sessao ao guarda de entrada do orquestrador."""

from __future__ import annotations

import time
from typing import Any

from src.domain.risk.session_risk_brakes import (
    RiskBrakeVerdict,
    SessionRiskBrakesConfig,
    SessionRiskSnapshot,
    evaluate_session_risk_brakes,
)


def build_risk_brakes_config(config: dict[str, Any] | None) -> SessionRiskBrakesConfig:
    """Constrói configuracao imutavel de freios a partir de risk_management.brakes."""
    risk = (config or {}).get("risk_management") or {}
    brakes = risk.get("brakes") if isinstance(risk, dict) else None
    raw = brakes if isinstance(brakes, dict) else {}
    return SessionRiskBrakesConfig(
        stop_loss_pct=float(raw.get("stop_loss_pct", 0.0) or 0.0),
        max_drawdown_pct=float(raw.get("max_drawdown_pct", 0.0) or 0.0),
        max_trades_per_session=int(raw.get("max_trades_per_session", 0) or 0),
        max_consecutive_losses=int(raw.get("max_consecutive_losses", 0) or 0),
        cooldown_seconds=float(raw.get("cooldown_seconds", 0.0) or 0.0),
        kill_switch_active=bool(raw.get("kill_switch_active", False)),
    )


def build_risk_snapshot(orch: Any, *, now_epoch: float | None = None) -> SessionRiskSnapshot:
    """Captura o estado instantaneo de risco da sessao sem efeitos colaterais."""
    risk = getattr(orch, "risk_manager", None)
    initial_balance = float(
        getattr(risk, "initial_bankroll", None)
        or getattr(getattr(orch, "state", None), "initial_balance", None)
        or getattr(getattr(orch, "state", None), "balance", 0.0)
        or 0.0
    )
    realized_pnl = float(getattr(risk, "total_session_profit", 0.0) or 0.0)
    peak_pnl = float(getattr(risk, "peak_session_profit", 0.0) or 0.0)
    trades_count = int(getattr(risk, "session_trade_count", 0) or 0)
    consecutive_losses = int(getattr(risk, "consecutive_losses", 0) or 0)
    last_loss_epoch = float(getattr(risk, "last_loss_epoch", 0.0) or 0.0)
    return SessionRiskSnapshot(
        initial_balance=initial_balance,
        realized_pnl=realized_pnl,
        peak_pnl=peak_pnl,
        trades_count=trades_count,
        consecutive_losses=consecutive_losses,
        last_loss_epoch=last_loss_epoch,
        now_epoch=time.time() if now_epoch is None else now_epoch,
        reconciliation_pending=bool(getattr(orch, "_reconciliation_pending", False)),
        data_gap_active=bool(getattr(orch, "_data_gap_active", False)),
        stale_quote=bool(getattr(orch, "_stale_quote_active", False)),
    )


def evaluate_orchestrator_risk_brakes(orch: Any, *, now_epoch: float | None = None) -> RiskBrakeVerdict:
    """Avalia freios de perda, drawdown, cooldown e integridade antes de novas entradas."""
    cfg = build_risk_brakes_config(getattr(orch, "config", None))
    snap = build_risk_snapshot(orch, now_epoch=now_epoch)
    return evaluate_session_risk_brakes(cfg, snap)


def risk_brakes_block_reason(orch: Any, *, now_epoch: float | None = None) -> str | None:
    """Retorna motivo textual de bloqueio ou None quando entradas estao liberadas."""
    risk_cfg = (getattr(orch, "config", None) or {}).get("risk_management") or {}
    brakes = risk_cfg.get("brakes") if isinstance(risk_cfg, dict) else None
    if not isinstance(brakes, dict) or not bool(brakes.get("enabled", False)):
        return None
    verdict = evaluate_orchestrator_risk_brakes(orch, now_epoch=now_epoch)
    return None if verdict.allowed else verdict.reason
