"""Testes unitarios dos freios operacionais de integridade e kill-switch (sem stop loss)."""

from __future__ import annotations

import pytest

from src.domain.risk.session_risk_brakes import (
    SessionRiskBrakesConfig,
    SessionRiskSnapshot,
    evaluate_session_risk_brakes,
)


def _snap(**overrides: object) -> SessionRiskSnapshot:
    return SessionRiskSnapshot(**overrides)  # type: ignore[arg-type]


def test_config_valida_limites_invalidos() -> None:
    """Rejeita configuracoes operacionais fora das faixas seguras."""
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
    verdict = evaluate_session_risk_brakes(cfg, _snap())
    assert verdict.allowed is True and verdict.reason == "ok"
