"""Invariantes operacionais da configuracao do motor Laya."""

import json

import pytest

from src.domain.models.laya_execution import (
    laya_entry_window_seconds,
    laya_execution_mode,
    validate_laya_execution_settings,
)
from src.domain.models.typed_settings import parse_typed_settings
from src.domain.risk.kelly_recovery import sizing_from_config
from src.domain.risk.laya_stake import demo_stake_sizing
from src.domain.services.virtual_loss_gate import VirtualLossState
from src.shared.paths import repo_path


def test_ssot_preserva_contrato_m1_e_risco_da_demo():
    """Confere ativo, contrato e limites efetivos da configuracao versionada."""
    settings = json.loads(repo_path("config", "settings.json").read_text(encoding="utf-8"))
    risk = settings["risk_management"]
    params = risk["params"]
    kelly = risk["kelly"]
    assert isinstance(settings["anchor"], str) and settings["anchor"]
    assert settings["symbols"] == [settings["anchor"]]
    assert settings["data_handler"]["micro_granularity"] == 60
    assert settings["data_handler"]["mini_granularity"] == 60
    assert (
        settings["orchestrator"]["signature_boundary_seconds"]
        == settings["orchestrator"]["cycle_interval_seconds"]
        == 60
    )
    assert (params["duration"], params["duration_unit"]) == (1, "m")
    assert kelly["mode"] == "kelly_selective"
    assert kelly["floor_enabled"] is False and risk["recovery"]["enabled"] is False
    assert risk["paroli"] == {"enabled": False, "max_steps": 2}
    assert laya_execution_mode(settings) == "demo_probe"
    assert laya_entry_window_seconds(settings) == 15
    assert settings["laya"]["context_candles"] == 6
    assert settings["laya"]["indicators"]["bars_window"] == 250
    assert settings["laya"]["virtual_loss"] == {
        "enabled": True,
        "threshold": 1,
        "mode": "consecutive",
        "reset_on_demo_settle": True,
        "demo_min_probability": 0.51,
    }
    assert settings["orchestrator"]["execution"]["retry_slippage_once"] is True
    assert settings["orchestrator"]["execution"]["max_adverse_spot_slippage_atr"] == 0.05
    assert isinstance(settings["laya"]["unified_shadow"]["enforce_artifact_for_demo"], bool)
    assert risk["recovery"]["method"] == "loss_plus_win"
    assert "stop_loss_pct" not in params and "max_drawdown_pct" not in params
    forbidden_stop_loss_keys = {
        "stop_loss_pct",
        "max_daily_loss_pct",
        "max_drawdown_pct",
        "max_consecutive_losses",
        "cooldown_seconds",
        "max_trades_per_session",
        "max_trades_per_day",
        "daily_timezone",
    }
    assert forbidden_stop_loss_keys.isdisjoint(params)
    assert forbidden_stop_loss_keys.isdisjoint(risk.get("brakes", {}))
    assert risk["recovery"]["max_stake_pct"] == 0.01
    assert 0 < kelly["base_pct"] <= kelly["max_base_pct"] <= params["max_stake_pct"] <= 0.05
    first = sizing_from_config(10_000, 0.65, 0.78, 0, risk, initial=True)
    assert first.stake == round(10_000 * kelly["base_pct"], 2)
    assert first.source == "BASE"
    rec_enabled = {**risk, "recovery": {**risk["recovery"], "enabled": True}}
    rec = sizing_from_config(10_000, 0.58, 0.78, 50.63, rec_enabled)
    assert rec.source == "RECOVERY" and first.stake < rec.stake <= 10_000 * risk["recovery"]["max_stake_pct"]
    base_only = sizing_from_config(10_000, 0.532, 0.78, 50.63, risk)
    assert base_only.source == "SKIP" and base_only.stake == 0
    assert kelly["min_edge"] == 0.0
    assert sizing_from_config(10_000, 0.50, 0.78, 50.63, risk).stake == 0
    ungated_risk = {**risk, "kelly": {**kelly, "min_edge": -1.0}}
    with pytest.raises(ValueError, match="min_edge"):
        sizing_from_config(10_000, 0.55, 0.78, 50.63, ungated_risk, initial=True)
    assert sizing_from_config(10_000, 0.99, 0.78, 0, risk).stake <= 10_000 * params["max_stake_pct"]
    invalid = json.loads(json.dumps(settings))
    invalid["risk_management"]["params"]["contract_type"] = "INVALID_CONTRACT"
    with pytest.raises(ValueError, match="RISE/FALL"):
        parse_typed_settings(invalid)


@pytest.mark.parametrize(
    ("secao", "chave", "valor"),
    [
        ("data_handler", "micro_granularity", 300),
        ("data_handler", "mini_granularity", 300),
        ("orchestrator", "cycle_interval_seconds", 300),
        ("laya", "entry_window_seconds", 14),
        ("params", "duration", 5),
        ("params", "duration_unit", "s"),
    ],
)
def test_startup_recusa_desacordo_temporal(secao, chave, valor):
    """Impede iniciar o motor com fontes, contrato ou orçamento divergentes."""
    settings = json.loads(repo_path("config", "settings.json").read_text(encoding="utf-8"))
    settings["risk_management"]["params"]["contract_type"] = "CALL"
    bloco = settings["risk_management"]["params"] if secao == "params" else settings[secao]
    bloco[chave] = valor
    with pytest.raises(ValueError):
        validate_laya_execution_settings(settings)


def test_estudo_recusa_dolar_acima_do_teto_e_estado_virtual_invalido():
    """Rejeita a ordem formal que exigiria exceder o teto e descarta período inválido."""
    assert demo_stake_sizing(19, 0.78, {}, "demo_probe", 0.65, 0.35, formal_study=True).stake == 0
    assert VirtualLossState.from_dict({"period_seconds": -60, "losses": 2}) == VirtualLossState()
