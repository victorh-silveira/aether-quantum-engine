"""Testes unitarios dos freios de risco de sessao, cooldown e kill-switch."""

from __future__ import annotations

import pytest

from src.domain.risk.session_risk_brakes import (
    SessionRiskBrakesConfig,
    SessionRiskSnapshot,
    evaluate_session_risk_brakes,
)


def _snap(**overrides: object) -> SessionRiskSnapshot:
    base: dict[str, object] = {
        "initial_balance": 1000.0,
        "realized_pnl": 0.0,
        "peak_pnl": 0.0,
        "trades_count": 0,
        "consecutive_losses": 0,
        "last_loss_epoch": 0.0,
        "now_epoch": 1000.0,
    }
    base.update(overrides)
    return SessionRiskSnapshot(**base)  # type: ignore[arg-type]


def test_config_valida_limites_invalidos() -> None:
    """Rejeita configuracoes fora das faixas seguras."""
    with pytest.raises(ValueError, match="stop_loss_pct"):
        SessionRiskBrakesConfig(stop_loss_pct=0.5)
    with pytest.raises(ValueError, match="max_drawdown_pct"):
        SessionRiskBrakesConfig(max_drawdown_pct=-0.01)
    with pytest.raises(ValueError, match="max_daily_loss_pct"):
        SessionRiskBrakesConfig(max_daily_loss_pct=0.5)
    with pytest.raises(ValueError, match="max_trades_per_session"):
        SessionRiskBrakesConfig(max_trades_per_session=-1)
    with pytest.raises(ValueError, match="max_trades_per_day"):
        SessionRiskBrakesConfig(max_trades_per_day=-1)
    with pytest.raises(ValueError, match="max_consecutive_losses"):
        SessionRiskBrakesConfig(max_consecutive_losses=-1)
    with pytest.raises(ValueError, match="cooldown_seconds"):
        SessionRiskBrakesConfig(cooldown_seconds=-5.0)
    with pytest.raises(ValueError, match="max_quote_age_decision_seconds"):
        SessionRiskBrakesConfig(max_quote_age_decision_seconds=-1.0)
    with pytest.raises(ValueError, match="max_quote_age_send_seconds"):
        SessionRiskBrakesConfig(max_quote_age_send_seconds=-1.0)
    with pytest.raises(ValueError, match="max_tick_age_seconds"):
        SessionRiskBrakesConfig(max_tick_age_seconds=-1.0)
    with pytest.raises(ValueError, match="max_future_clock_skew_seconds"):
        SessionRiskBrakesConfig(max_future_clock_skew_seconds=-1.0)
    with pytest.raises(ValueError, match="required_candles"):
        SessionRiskBrakesConfig(required_candles=0)


def test_freios_operacionais_bloqueiam_falhas_e_kill_switch() -> None:
    """Garante prioridade do kill-switch, reconciliacao, lacuna e cotacao velha."""
    cfg = SessionRiskBrakesConfig()
    assert evaluate_session_risk_brakes(SessionRiskBrakesConfig(kill_switch_active=True), _snap()).reason == (
        "kill_switch_manual"
    )
    assert evaluate_session_risk_brakes(SessionRiskBrakesConfig(kill_switch_unavailable=True), _snap()).reason == (
        "kill_switch_unavailable"
    )
    assert evaluate_session_risk_brakes(cfg, _snap(state_corrupted=True)).reason == "risk_state_corrupted"
    assert evaluate_session_risk_brakes(cfg, _snap(reconciliation_pending=True)).reason == "reconciliation_pending"
    assert evaluate_session_risk_brakes(cfg, _snap(data_gap_active=True)).reason == "data_gap"
    assert evaluate_session_risk_brakes(cfg, _snap(stale_quote=True)).reason == "stale_quote"


def test_freios_financeiros_e_cooldown() -> None:
    """Aciona limites diarios, de sessao, stop-loss, drawdown e cooldown pos-perdas."""
    cfg = SessionRiskBrakesConfig(
        stop_loss_pct=0.02,
        max_drawdown_pct=0.03,
        max_trades_per_session=5,
        max_daily_loss_pct=0.02,
        max_trades_per_day=6,
        max_consecutive_losses=3,
        cooldown_seconds=120.0,
    )
    assert evaluate_session_risk_brakes(cfg, _snap(daily_opened_trades_count=6)).reason == "risk_max_trades_day"
    assert (
        evaluate_session_risk_brakes(cfg, _snap(daily_initial_balance=1000.0, daily_realized_pnl=-10.0)).allowed is True
    )
    assert (
        evaluate_session_risk_brakes(cfg, _snap(daily_initial_balance=1000.0, daily_realized_pnl=-20.0)).reason
        == "risk_daily_loss"
    )
    assert evaluate_session_risk_brakes(cfg, _snap(trades_count=5)).reason == "risk_max_trades_session"
    assert evaluate_session_risk_brakes(cfg, _snap(realized_pnl=-20.0)).reason == "risk_stop_loss"
    assert evaluate_session_risk_brakes(cfg, _snap(peak_pnl=50.0, realized_pnl=19.0)).reason == "risk_max_drawdown"
    assert (
        evaluate_session_risk_brakes(cfg, _snap(consecutive_losses=3, last_loss_epoch=950.0, now_epoch=1000.0)).reason
        == "risk_consecutive_losses_cooldown"
    )
    verdict = evaluate_session_risk_brakes(cfg, _snap(consecutive_losses=3, last_loss_epoch=800.0, now_epoch=1000.0))
    assert verdict.allowed is True and verdict.reason == "ok"


def test_freios_desativados_permitem_compra() -> None:
    """Libera quando os limites estao zerados e nao ha falha operacional."""
    cfg = SessionRiskBrakesConfig(
        stop_loss_pct=0.0,
        max_drawdown_pct=0.0,
        max_trades_per_session=0,
        max_daily_loss_pct=0.0,
        max_trades_per_day=0,
        max_consecutive_losses=0,
        cooldown_seconds=0.0,
    )
    assert evaluate_session_risk_brakes(cfg, _snap(realized_pnl=-500.0, trades_count=99)).allowed is True
    cfg_no_cd = SessionRiskBrakesConfig(max_consecutive_losses=2, cooldown_seconds=0.0)
    assert (
        evaluate_session_risk_brakes(cfg_no_cd, _snap(consecutive_losses=2)).reason
        == "risk_consecutive_losses_cooldown"
    )
