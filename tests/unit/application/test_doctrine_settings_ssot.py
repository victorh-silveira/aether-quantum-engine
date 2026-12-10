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
    assert 0 < kelly["base_pct"] <= kelly["max_base_pct"] <= params["max_stake_pct"] <= 0.05
    first = sizing_from_config(10_000, 0.65, 0.78, 0, risk, initial=True)
    assert first.stake == round(10_000 * kelly["base_pct"], 2)
    assert first.source == "BASE"
    assert kelly["min_edge"] == -1.0
    assert sizing_from_config(10_000, 0.55, 0.78, 0, risk, initial=True).stake == round(10_000 * kelly["base_pct"], 2)
    gated_risk = {**risk, "kelly": {**kelly, "min_edge": 0.0}}
    assert sizing_from_config(10_000, 0.55, 0.78, 0, gated_risk, initial=True).stake == 0
