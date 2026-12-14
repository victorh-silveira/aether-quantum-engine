"""Invariantes operacionais da configuracao do motor Laya."""

import json

from src.domain.risk.kelly_recovery import sizing_from_config
from src.shared.paths import repo_path


def test_ssot_preserva_contrato_m5_e_risco_seletivo():
    """Confere ativo, contrato e limites efetivos da configuracao versionada."""
    settings = json.loads(repo_path("config", "settings.json").read_text(encoding="utf-8"))
    risk = settings["risk_management"]
    params = risk["params"]
    kelly = risk["kelly"]
    assert settings["anchor"] == "R_10" and settings["symbols"] == ["R_10"]
    assert settings["data_handler"]["micro_granularity"] == 300
    assert (params["duration"], params["duration_unit"]) == (5, "m")
    assert kelly["mode"] == "kelly_selective"
    assert kelly["floor_enabled"] is False and risk["recovery"]["enabled"] is False
    assert risk["paroli"] == {"enabled": True, "max_steps": 2}
    assert "stop_loss_pct" not in params
    assert 0 < kelly["base_pct"] <= kelly["max_base_pct"] <= params["max_stake_pct"] <= 0.05
    first = sizing_from_config(10_000, 0.65, 0.78, 0, risk, initial=True)
    assert first.stake == round(10_000 * kelly["base_pct"], 2)
    assert first.source == "BASE"
    base_only = sizing_from_config(10_000, 0.532, 0.78, 50.63, risk)
    assert base_only.source == "BASE" and base_only.stake == round(10_000 * kelly["base_pct"], 2)
    recovery_risk = {**risk, "recovery": {**risk["recovery"], "enabled": True}}
    rec = sizing_from_config(10_000, 0.532, 0.78, 50.63, recovery_risk)
    assert rec.source == "RECOVERY" and rec.stake == 64.92 and rec.stake <= 10_000 * params["max_stake_pct"]
    assert kelly["min_edge"] == -0.08
    assert sizing_from_config(10_000, 0.50, 0.78, 50.63, risk).stake == 0
    ungated_risk = {**risk, "kelly": {**kelly, "min_edge": -1.0}}
    assert sizing_from_config(10_000, 0.55, 0.78, 0, ungated_risk, initial=True).stake == round(
        10_000 * kelly["base_pct"], 2
    )
