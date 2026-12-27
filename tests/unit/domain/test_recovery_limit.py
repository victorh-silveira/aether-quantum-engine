"""Verifica as parcelas do Recovery."""

import json

import pytest

from src.domain.risk.kelly_recovery import sizing_from_config
from src.domain.risk.laya_stake import demo_stake_sizing
from src.domain.risk.risk_manager import RiskManager
from src.shared.paths import repo_path


RISK = {
    **json.loads(repo_path("config", "settings.json").read_text())["risk_management"],
    "sizing": {"mode": "kelly_selective"},
}


def test_retomada():
    """Preserva o residual até a troca explícita da sessão."""
    manager = RiskManager(RISK)
    manager.reset_session(10000)
    manager.on_trade_settled(1, -150)
    manager.on_trade_settled(2, -0.01)
    restored = RiskManager(RISK)
    restored.restore_state(manager.get_state())
    assert restored.pending_loss == 150.01
    restored.reset_session(9000)
    assert restored.pending_loss == restored.session_trade_count == 0
    assert restored.on_trade_settled(1, -150) == 0


def test_pico_realizado():
    """Reproduz os saldos anteriores ao ciclo 123."""
    manager = RiskManager(RISK)
    manager.reset_session(11016.10)
    manager.on_trade_settled(1, 129.79)
    manager.on_trade_settled(2, -182.41)
    assert manager.peak_session_profit == 129.79
    assert manager.total_session_profit == -52.62


@pytest.mark.parametrize("score", [0.99, 0.51])
def test_parcelas_demo(score):
    """Aplica os limites ao Kelly e ao piso demo com Recovery explicitamente habilitado."""
    rec_risk = {**RISK, "recovery": {**RISK["recovery"], "enabled": True}}
    result = demo_stake_sizing(10000.99, 0.8, rec_risk, "demo_probe", score, 1, pending_loss=400)
    assert 0 < result.stake <= 100
    assert result.recovery_steps > 1


def test_limites_invalidos_e_fallback():
    """Recusa percentuais inválidos e verifica o piso demo."""
    with pytest.raises(ValueError, match="Recovery"):
        sizing_from_config(10000, 0.8, 0.8, 50, {**RISK, "recovery": {"max_stake_pct": -1}})
    assert demo_stake_sizing(0, 0.8, RISK, "demo_probe", 0.7, 1).stake == 0
    assert demo_stake_sizing(10000, 0.8, RISK, "kelly", None, 1).stake == 0
    assert demo_stake_sizing(10000, 0.8, RISK, "demo_probe", 0.51, 1).stake == 50
    assert sizing_from_config(100, 0.556, 0.8, 0, {"kelly": {"floor_enabled": False}}).stake == 0
