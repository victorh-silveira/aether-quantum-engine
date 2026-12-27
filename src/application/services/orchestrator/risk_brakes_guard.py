"""Integracao dos freios puros de risco de sessao ao guarda de entrada do orquestrador."""

from __future__ import annotations

import os
import time
from math import isfinite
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
        max_quote_age_decision_seconds=float(raw.get("max_quote_age_decision_seconds", 2.0) or 2.0),
        max_quote_age_send_seconds=float(raw.get("max_quote_age_send_seconds", 3.0) or 3.0),
        max_tick_age_seconds=float(raw.get("max_tick_age_seconds", 2.0) or 2.0),
        max_future_clock_skew_seconds=float(raw.get("max_future_clock_skew_seconds", 1.0) or 1.0),
        required_candles=int(raw.get("required_candles", 250) or 250),
        kill_switch_active=bool(raw.get("kill_switch_active", False)) or kill_switch_active,
        kill_switch_unavailable=kill_switch_unavailable,
    )


def _has_data_gap(orch: Any, cfg: SessionRiskBrakesConfig, now_epoch: float) -> bool:
    """Verifica lacuna de dados de forma fail-closed por tick e velas M1."""
    if bool(getattr(orch, "_data_gap_active", False)):
        return True
    stream = getattr(orch, "stream", None)
    anchor = getattr(orch, "anchor", None)
    last_tick_time = getattr(orch, "last_tick_time", None)
    if last_tick_time is None and stream is not None and isinstance(anchor, str) and anchor:
        tick_buf = getattr(stream, "tick_buffer", None)
        latest_fn = getattr(tick_buf, "latest_tick_epoch", None) if tick_buf is not None else None
        if callable(latest_fn):
            last_tick_time = latest_fn(anchor)
    if (
        isinstance(last_tick_time, bool)
        or not isinstance(last_tick_time, (int, float))
        or not isfinite(last_tick_time)
        or last_tick_time <= 0.0
        or (now_epoch - float(last_tick_time)) > cfg.max_tick_age_seconds
        or (float(last_tick_time) - now_epoch) > cfg.max_future_clock_skew_seconds
    ):
        return True
    get_closed = getattr(stream, "get_closed_candles", None) if stream is not None else None
    if not (callable(get_closed) and isinstance(anchor, str) and anchor):
        return True
    candles = get_closed(anchor, 60)
    if not isinstance(candles, (list, tuple)) or len(candles) < cfg.required_candles:
        return True
    tail = candles[-cfg.required_candles :]
    epochs = [int(c.epoch) for c in tail]
    if len(set(epochs)) != len(epochs):
        return True
    if any(epochs[i] - epochs[i - 1] != 60 for i in range(1, len(epochs))):
        return True
    expected_last_closed = (int(now_epoch) // 60) * 60 - 60
    return epochs[-1] != expected_last_closed


def _has_stale_quote(
    orch: Any,
    cfg: SessionRiskBrakesConfig,
    now_epoch: float,
    *,
    quote_phase: str = "decision",
) -> bool:
    """Verifica idade da ultima cotacao de forma fail-closed conforme a fase."""
    if bool(getattr(orch, "_stale_quote_active", False)):
        return True
    if quote_phase == "pre_quote":
        return False
    max_age = cfg.max_quote_age_send_seconds if quote_phase == "send" else cfg.max_quote_age_decision_seconds
    captured_at = getattr(orch, "_last_quote_captured_at", None)
    if (
        isinstance(captured_at, bool)
        or not isinstance(captured_at, (int, float))
        or not isfinite(captured_at)
        or captured_at <= 0.0
        or (float(captured_at) - now_epoch) > cfg.max_future_clock_skew_seconds
    ):
        return True
    return (now_epoch - float(captured_at)) > max_age


_REQUIRED_RISK_FIELDS = (
    "initial_bankroll",
    "total_session_profit",
    "peak_session_profit",
    "session_trade_count",
    "consecutive_losses",
    "daily_initial_bankroll",
    "daily_realized_pnl",
    "daily_opened_trade_count",
)


def _is_risk_state_invalid(risk: Any) -> bool:
    """Valida presenca e finitude do estado de risco em modo fail-closed."""
    if risk is None or bool(getattr(risk, "state_corrupted", False)):
        return True
    for field_name in _REQUIRED_RISK_FIELDS:
        val = getattr(risk, field_name, None)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(float(val)):
            return True
    last_loss = getattr(risk, "last_loss_epoch", None)
    consec = int(getattr(risk, "consecutive_losses", 0))
    if last_loss is None:
        return consec > 0
    return (
        isinstance(last_loss, bool)
        or not isinstance(last_loss, (int, float))
        or not isfinite(float(last_loss))
        or float(last_loss) < 0.0
    )


def build_risk_snapshot(
    orch: Any,
    *,
    now_epoch: float | None = None,
    cfg: SessionRiskBrakesConfig | None = None,
    quote_phase: str = "decision",
) -> SessionRiskSnapshot:
    """Captura o estado instantaneo de risco da sessao e do dia sem efeitos colaterais."""
    now_ts = time.time() if now_epoch is None else float(now_epoch)
    risk = getattr(orch, "risk_manager", None)
    active_cfg = cfg if cfg is not None else build_risk_brakes_config(getattr(orch, "config", None))
    if _is_risk_state_invalid(risk):
        return SessionRiskSnapshot(
            initial_balance=0.0,
            realized_pnl=0.0,
            peak_pnl=0.0,
            trades_count=0,
            consecutive_losses=0,
            last_loss_epoch=0.0,
            now_epoch=now_ts,
            reconciliation_pending=bool(getattr(orch, "_reconciliation_pending", False)),
            data_gap_active=_has_data_gap(orch, active_cfg, now_ts),
            stale_quote=_has_stale_quote(orch, active_cfg, now_ts, quote_phase=quote_phase),
            state_corrupted=True,
        )
    if callable(getattr(risk, "ensure_daily_window", None)):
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
        data_gap_active=_has_data_gap(orch, active_cfg, now_ts),
        stale_quote=_has_stale_quote(orch, active_cfg, now_ts, quote_phase=quote_phase),
        state_corrupted=False,
    )


async def refresh_kill_switch_state(orch: Any) -> None:
    """Atualiza o estado dinamico do kill-switch reutilizando o cliente Redis."""
    config = getattr(orch, "config", None) or {}
    brakes = (config.get("risk_management") or {}).get("brakes")
    if not isinstance(brakes, dict) or not bool(brakes.get("enabled", False)):
        orch._kill_switch_active = False
        orch._kill_switch_unavailable = False
        orch._kill_switch_error = ""
        return
    logger = orch.__dict__.get("logger")
    store = getattr(orch, "_kill_switch_store", None)
    if store is None:
        redis_cfg = (config.get("infra") or {}).get("redis") or {}
        has_url = bool(str(redis_cfg.get("url") or "").strip() or (os.getenv("AETHER_REDIS_URL") or "").strip())
        if not has_url:
            orch._kill_switch_active = False
            orch._kill_switch_unavailable = True
            orch._kill_switch_error = "redis_url_ausente"
            if callable(getattr(logger, "warning", None)):
                logger.warning("KILL_SWITCH_UNAVAILABLE | causa=redis_url_ausente")
            return
        confirmed_mode = getattr(orch, "_confirmed_account_mode", None) or getattr(
            getattr(orch, "state", None), "account_mode", None
        )
        store = kill_switch_store_from_config(
            config,
            account_mode=str(confirmed_mode) if confirmed_mode is not None else None,
        )
        orch._kill_switch_store = store
    state = await store.read_state()
    orch._kill_switch_active = state.active
    orch._kill_switch_unavailable = state.unavailable
    orch._kill_switch_error = state.error
    if state.unavailable and callable(getattr(logger, "warning", None)):
        logger.warning(
            "KILL_SWITCH_UNAVAILABLE | redis=%s | modo=%s | causa=%s",
            getattr(store, "endpoint", "n/d"),
            state.account_mode or "n/d",
            state.error or "desconhecida",
        )


async def close_kill_switch_store(orch: Any) -> None:
    """Fecha e limpa o store reutilizavel de kill-switch no encerramento."""
    store = getattr(orch, "_kill_switch_store", None)
    if store is not None and callable(getattr(store, "close", None)):
        await store.close()
    orch._kill_switch_store = None


def evaluate_orchestrator_risk_brakes(
    orch: Any,
    *,
    now_epoch: float | None = None,
    quote_phase: str = "decision",
) -> RiskBrakeVerdict:
    """Avalia freios de perda, drawdown, cooldown e integridade antes de novas entradas."""
    cfg = build_risk_brakes_config(
        getattr(orch, "config", None),
        kill_switch_active=bool(getattr(orch, "_kill_switch_active", False)),
        kill_switch_unavailable=bool(getattr(orch, "_kill_switch_unavailable", False)),
    )
    snap = build_risk_snapshot(orch, now_epoch=now_epoch, cfg=cfg, quote_phase=quote_phase)
    return evaluate_session_risk_brakes(cfg, snap)


def risk_brakes_block_reason(
    orch: Any,
    *,
    now_epoch: float | None = None,
    quote_phase: str = "decision",
) -> str | None:
    """Retorna motivo textual de bloqueio ou None quando entradas estao liberadas."""
    risk_cfg = (getattr(orch, "config", None) or {}).get("risk_management") or {}
    brakes = risk_cfg.get("brakes") if isinstance(risk_cfg, dict) else None
    if not isinstance(brakes, dict) or not bool(brakes.get("enabled", False)):
        return None
    verdict = evaluate_orchestrator_risk_brakes(orch, now_epoch=now_epoch, quote_phase=quote_phase)
    return None if verdict.allowed else verdict.reason
