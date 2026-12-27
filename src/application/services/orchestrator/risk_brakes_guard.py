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
from src.infrastructure.state.kill_switch_store import kill_switch_store_from_config


def build_risk_brakes_config(
    config: dict[str, Any] | None,
    *,
    kill_switch_active: bool = False,
    kill_switch_unavailable: bool = False,
) -> SessionRiskBrakesConfig:
    """Constroi configuracao imutavel de freios a partir de risk_management.brakes."""
    risk = (config or {}).get("risk_management") or {}
    brakes = risk.get("brakes") if isinstance(risk, dict) else None
    raw = brakes if isinstance(brakes, dict) else {}
    return SessionRiskBrakesConfig(
        stop_loss_pct=float(raw.get("stop_loss_pct", 0.0) or 0.0),
        max_drawdown_pct=float(raw.get("max_drawdown_pct", 0.0) or 0.0),
        max_trades_per_session=int(raw.get("max_trades_per_session", 0) or 0),
        max_daily_loss_pct=float(raw.get("max_daily_loss_pct", 0.0) or 0.0),
        max_trades_per_day=int(raw.get("max_trades_per_day", 0) or 0),
        max_consecutive_losses=int(raw.get("max_consecutive_losses", 0) or 0),
        cooldown_seconds=float(raw.get("cooldown_seconds", 0.0) or 0.0),
        max_quote_age_seconds=float(raw.get("max_quote_age_seconds", 5.0) or 5.0),
        kill_switch_active=bool(raw.get("kill_switch_active", False)) or kill_switch_active,
        kill_switch_unavailable=kill_switch_unavailable,
    )


def _has_data_gap(orch: Any, now_epoch: float) -> bool:
    """Verifica lacuna de dados por override, tick obsoleto ou velas M1 nao contiguas."""
    if bool(getattr(orch, "_data_gap_active", False)):
        return True
    last_tick_time = getattr(orch, "last_tick_time", None)
    if isinstance(last_tick_time, (int, float)) and last_tick_time > 0:
        orch_cfg = (getattr(orch, "config", None) or {}).get("orchestrator") or {}
        stale_tick_seconds = float(orch_cfg.get("watchdog_stale_tick_seconds", 60) or 60)
        if stale_tick_seconds > 0.0 and (now_epoch - float(last_tick_time)) > stale_tick_seconds:
            return True
    stream = getattr(orch, "stream", None)
    anchor = getattr(orch, "anchor", None)
    get_closed = getattr(stream, "get_closed_candles", None) if stream is not None else None
    if callable(get_closed) and isinstance(anchor, str) and anchor:
        candles = get_closed(anchor, 60)
        if isinstance(candles, (list, tuple)):
            if len(candles) < 51:
                return True
            tail = candles[-51:]
            if any(int(tail[i].epoch) - int(tail[i - 1].epoch) != 60 for i in range(1, len(tail))):
                return True
    return False


def _has_stale_quote(orch: Any, cfg: SessionRiskBrakesConfig, now_epoch: float) -> bool:
    """Verifica idade da ultima cotacao capturada contra max_quote_age_seconds."""
    if bool(getattr(orch, "_stale_quote_active", False)):
        return True
    captured_at = getattr(orch, "_last_quote_captured_at", None)
    if isinstance(captured_at, (int, float)) and captured_at > 0 and cfg.max_quote_age_seconds > 0.0:
        return (now_epoch - float(captured_at)) > cfg.max_quote_age_seconds
    return False


def build_risk_snapshot(
    orch: Any,
    *,
    now_epoch: float | None = None,
    cfg: SessionRiskBrakesConfig | None = None,
) -> SessionRiskSnapshot:
    """Captura o estado instantaneo de risco da sessao e do dia sem efeitos colaterais."""
    now_ts = time.time() if now_epoch is None else float(now_epoch)
    risk = getattr(orch, "risk_manager", None)
    if risk is not None and callable(getattr(risk, "ensure_daily_window", None)):
        risk.ensure_daily_window(now_ts)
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
    daily_initial_balance = float(getattr(risk, "daily_initial_bankroll", 0.0) or 0.0)
    daily_realized_pnl = float(getattr(risk, "daily_realized_pnl", 0.0) or 0.0)
    daily_opened_trades_count = int(getattr(risk, "daily_opened_trade_count", 0) or 0)
    active_cfg = cfg if cfg is not None else build_risk_brakes_config(getattr(orch, "config", None))
    return SessionRiskSnapshot(
        initial_balance=initial_balance,
        realized_pnl=realized_pnl,
        peak_pnl=peak_pnl,
        trades_count=trades_count,
        consecutive_losses=consecutive_losses,
        last_loss_epoch=last_loss_epoch,
        now_epoch=now_ts,
        daily_initial_balance=daily_initial_balance,
        daily_realized_pnl=daily_realized_pnl,
        daily_opened_trades_count=daily_opened_trades_count,
        reconciliation_pending=bool(getattr(orch, "_reconciliation_pending", False)),
        data_gap_active=_has_data_gap(orch, now_ts),
        stale_quote=_has_stale_quote(orch, active_cfg, now_ts),
    )


async def refresh_kill_switch_state(orch: Any) -> None:
    """Atualiza o estado dinamico do kill-switch a partir do Redis com semantica fail-closed."""
    config = getattr(orch, "config", None) or {}
    brakes = (config.get("risk_management") or {}).get("brakes")
    if not isinstance(brakes, dict) or not bool(brakes.get("enabled", False)):
        orch._kill_switch_active = False
        orch._kill_switch_unavailable = False
        return
    store = getattr(orch, "_kill_switch_store", None)
    created_locally = False
    if store is None:
        redis_cfg = (config.get("infra") or {}).get("redis") or {}
        if not redis_cfg.get("url"):
            return
        store = kill_switch_store_from_config(config)
        orch._kill_switch_store = store
        created_locally = True
    state = await store.read_state()
    orch._kill_switch_active = state.active
    orch._kill_switch_unavailable = state.unavailable
    if created_locally:
        await store.close()
        orch._kill_switch_store = None


def evaluate_orchestrator_risk_brakes(orch: Any, *, now_epoch: float | None = None) -> RiskBrakeVerdict:
    """Avalia freios de perda, drawdown, cooldown e integridade antes de novas entradas."""
    cfg = build_risk_brakes_config(
        getattr(orch, "config", None),
        kill_switch_active=bool(getattr(orch, "_kill_switch_active", False)),
        kill_switch_unavailable=bool(getattr(orch, "_kill_switch_unavailable", False)),
    )
    snap = build_risk_snapshot(orch, now_epoch=now_epoch, cfg=cfg)
    return evaluate_session_risk_brakes(cfg, snap)


def risk_brakes_block_reason(orch: Any, *, now_epoch: float | None = None) -> str | None:
    """Retorna motivo textual de bloqueio ou None quando entradas estao liberadas."""
    risk_cfg = (getattr(orch, "config", None) or {}).get("risk_management") or {}
    brakes = risk_cfg.get("brakes") if isinstance(risk_cfg, dict) else None
    if not isinstance(brakes, dict) or not bool(brakes.get("enabled", False)):
        return None
    verdict = evaluate_orchestrator_risk_brakes(orch, now_epoch=now_epoch)
    return None if verdict.allowed else verdict.reason
