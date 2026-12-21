"""Regressões de autorização por janela, manifesto e calibração do estudo."""

import json
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator.laya_study_cycle import (
    record_study_cycle,
    settle_pending_virtual_loss,
    study_evidence,
    virtual_loss_blocks_order,
)
from src.application.services.orchestrator.ws_study_account import reset_empty_demo_balance, update_study_account
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.laya_execution import (
    LayaEntryWindow,
    laya_entry_window_seconds,
    laya_execution_mode,
    validate_laya_execution_settings,
)
from src.domain.models.trade import TradeDirection
from src.domain.risk.laya_edge import has_positive_edge
from src.domain.services.virtual_loss_gate import VirtualLossState
from src.infrastructure.inference.laya_fingerprint import laya_model_version
from src.infrastructure.inference.laya_study_evidence import STUDY_SECONDS, laya_study_evidence, laya_study_id
from src.infrastructure.inference.laya_study_protocol import study_profile


START = 100 * 86400
MODEL = "laya@checkpoint:hash"


def test_protocolo_historico_recusado_no_runtime():
    """Bloqueia o manifesto histórico M5 no motor M1."""
    with pytest.raises(ValueError, match="Protocolo"):
        study_profile({"protocol": 1, "signal_period_seconds": 300, "duration_seconds": 300})


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def study(tmp_path):
    manifest = {
        "protocol": 2,
        "signal_period_seconds": 60,
        "model_version": MODEL,
        "account_id": "demo",
        "study_id": "r10-fit",
        "phase": "fit",
        "duration_seconds": 60,
        "start_epoch": START,
        "end_epoch": START + STUDY_SECONDS,
        "triage_report": "triage.json",
        "calibration": "fit.json",
    }
    triage = {
        **manifest,
        "source": "demo_shadow",
        "qualifies": True,
        "start_epoch": START - STUDY_SECONDS,
        "end_epoch": START,
        "return_ci95": [0.01, 0.1],
    }
    artifact = {
        "protocol": 2,
        "signal_period_seconds": 60,
        "model_version": MODEL,
        "source": "broker_demo",
        "symbol": "R_10",
        "duration_seconds": 60,
        "start_epoch": START - STUDY_SECONDS,
        "end_epoch": START,
        "last_settlement_epoch": START - 1,
        "bins": [{"side": "PUT", "low": 0.60, "high": 0.65, "count": 200, "days": 14, "p_win": 0.66, "p_lower": 0.60}],
    }
    path = tmp_path / "study.json"
    _write(path, manifest)
    _write(tmp_path / "triage.json", triage)
    decision = LayaDecision("R_10", TradeDirection.PUT, 0.62, 0.38, 0.62, 0.62, 100, {}, MODEL, "sig")
    return path, manifest, triage, artifact, decision, LayaEntryWindow(START - 60, 15, 60)


def _sign(artifact):
    payload = json.dumps(artifact, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {**artifact, "calibration_id": sha256(payload).hexdigest()}


def test_probe_needs_triage_but_no_calibrator(study):
    path, manifest, triage, _, decision, window = study
    evidence = laya_study_evidence(str(path), "demo_probe", decision, window)
    assert evidence is not None and evidence.prob_win is None
    assert laya_study_id(str(path), window.closed_at) == "r10-fit"
    assert laya_study_id(str(path), manifest["end_epoch"]) is None
    assert laya_study_id(None, window.closed_at) is None
    assert laya_study_id("arquivo-ausente", window.closed_at) is None
    assert laya_study_evidence(None, "demo_probe", decision, window) is None
    assert laya_study_evidence(str(path), "shadow", decision, window) is None
    assert laya_study_evidence(str(path), "demo_probe", replace(decision, symbol="R_25"), window) is None
    assert laya_study_evidence(str(path), "demo_probe", replace(decision, model_version="sem-revisao"), window) is None
    assert laya_study_evidence(str(path), "demo_probe", replace(decision, model_version="laya@outra"), window) is None
    assert laya_study_evidence(str(path), "demo_probe", decision, replace(window, candle_epoch=0)) is None
    assert laya_study_evidence(str(path), "kelly", decision, window) is None
    _write(path.parent / "triage.json", {**triage, "qualifies": False})
    assert laya_study_evidence(str(path), "demo_probe", decision, window) is None
    _write(path, [])
    assert laya_study_evidence(str(path), "demo_probe", decision, window) is None


def test_cycle_evidence_and_event_deduplication(study, monkeypatch):
    path, manifest, _, _, decision, window = study
    orch = SimpleNamespace(
        config={
            "laya": {"execution_mode": "demo_probe", "study_manifest": str(path)},
            "data_handler": {"micro_granularity": 60},
        },
        logger=MagicMock(),
    )
    monkeypatch.setattr("src.application.services.orchestrator.laya_study_cycle.time.time", lambda: START + 1)
    assert study_evidence(orch, decision, window) is not None
    assert study_evidence(orch, replace(decision, signal_signature=""), window) is None
    assert study_evidence(orch, decision, replace(window, candle_epoch=0)) is None
    record_study_cycle(orch, START, "skipped")
    record_study_cycle(orch, START, "skipped")
    record_study_cycle(orch, START + STUDY_SECONDS, "skipped")
    assert orch.logger.info.call_count == 1
    record_study_cycle(orch, START, "filled", 1, recovered=True, study_id="r10-fit")
    assert orch.logger.info.call_count == 2
    _write(path, {**manifest, "end_epoch": START + 1})
    assert laya_study_evidence(str(path), "demo_probe", decision, window) is None


def test_confirmation_uses_only_attributed_supported_broker_bins(study):
    path, manifest, _, artifact, decision, window = study
    _write(path, {**manifest, "phase": "confirm"})
    _write(path.parent / "fit.json", _sign(artifact))
    evidence = laya_study_evidence(str(path), "kelly", decision, window)
    assert evidence is not None and evidence.prob_lower == 0.60 and evidence.prob_win == 0.66
    assert laya_study_evidence(str(path), "kelly", replace(decision, prob_put=0.66), window) is None
    for field, value in (
        ("source", "public_ticks"),
        ("symbol", "R_25"),
        ("duration_seconds", 290),
        ("last_settlement_epoch", START),
        ("model_version", "laya@divergente"),
    ):
        _write(path.parent / "fit.json", _sign({**artifact, field: value}))
        assert laya_study_evidence(str(path), "kelly", decision, window) is None
    for field, value in (("count", 199), ("days", 13), ("p_lower", 0.99)):
        amended = {**artifact["bins"][0], field: value}
        _write(path.parent / "fit.json", _sign({**artifact, "bins": [amended]}))
        assert laya_study_evidence(str(path), "kelly", decision, window) is None
    _write(path.parent / "fit.json", {**_sign(artifact), "calibration_id": "hash-alterado"})
    assert laya_study_evidence(str(path), "kelly", decision, window) is None


def test_laya_settings_and_breakeven_are_fail_closed():
    assert laya_execution_mode({}) == "shadow"
    assert laya_entry_window_seconds({}) == 15
    for invalid in (-1, 0, 15.01, float("nan")):
        with pytest.raises(ValueError, match="entry_window_seconds"):
            validate_laya_execution_settings({"laya": {"entry_window_seconds": invalid}})
    with pytest.raises(ValueError, match="execution_mode"):
        validate_laya_execution_settings({"laya": {"execution_mode": "live"}})
    with pytest.raises(ValueError, match="Paroli"):
        validate_laya_execution_settings({"risk_management": {"paroli": {"enabled": True}}})
    with pytest.raises(ValueError, match="min_edge"):
        validate_laya_execution_settings({"risk_management": {"kelly": {"min_edge": float("nan")}}})
    assert not has_positive_edge(1 / 1.78, 0.78)
    assert not has_positive_edge(0.65, 0.0)
    assert not has_positive_edge(0.65, float("inf"))
    assert not has_positive_edge(1.1, 0.78)
    assert has_positive_edge(0.65, 0.78)


def test_runtime_fingerprint_changes_for_study_policy():
    config = {"laya": {"entry_window_seconds": 15}}
    original = laya_model_version("laya", "revision", config, "rubrica")
    assert original != laya_model_version("laya", "revision", config, "nova-rubrica")
    assert original == laya_model_version(
        "laya", "revision", {"laya": {**config["laya"], "execution_mode": "demo_probe"}}, "rubrica"
    )
    assert laya_model_version("laya", None, config, "rubrica") == "laya"


@pytest.mark.asyncio
async def test_study_account_is_rechecked_and_never_resets_balance():
    orch = SimpleNamespace(
        config={"laya": {"execution_mode": "demo_probe"}},
        trade_handler=SimpleNamespace(),
        auth=SimpleNamespace(rest_client=MagicMock(), open_trading_session=AsyncMock()),
    )
    valid = SimpleNamespace(account_type="demo", currency="USD", account_id="acct", balance=0)
    update_study_account(orch, valid)
    assert orch.trade_handler.laya_demo_account_id == "acct"
    assert await reset_empty_demo_balance(orch, valid) is valid
    orch.auth.rest_client.assert_not_called()
    with pytest.raises(ConnectionError, match="demo ativa"):
        update_study_account(orch, SimpleNamespace(account_type="real", currency="USD"))
    assert orch.trade_handler.laya_demo_account_id == ""
    update_study_account(orch)
    update_study_account(SimpleNamespace())


def test_demo_probe_without_manifest_requires_verified_demo_account(monkeypatch):
    """Permite demo_probe sem manifesto apenas com conta demo USD verificada."""
    monkeypatch.setattr("src.application.services.orchestrator.laya_study_cycle.time.time", lambda: START + 305.0)
    window = LayaEntryWindow(START, 15.0)
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.66, 0.66, 0.34, 0.66, 1.0, {}, "laya@rev", "sig")
    orch_ok = SimpleNamespace(
        config={"laya": {"execution_mode": "demo_probe"}},
        trade_handler=SimpleNamespace(laya_demo_account_id="DOT123"),
    )
    ev = study_evidence(orch_ok, decision, window)
    assert ev is not None and ev.study_id == "demo-live" and ev.account_id == "DOT123" and ev.mode == "demo_probe"

    orch_no_acct = SimpleNamespace(
        config={"laya": {"execution_mode": "demo_probe"}},
        trade_handler=SimpleNamespace(laya_demo_account_id=""),
    )
    assert study_evidence(orch_no_acct, decision, window) is None

    orch_kelly = SimpleNamespace(
        config={"laya": {"execution_mode": "kelly"}},
        trade_handler=SimpleNamespace(laya_demo_account_id="DOT123"),
    )
    assert study_evidence(orch_kelly, decision, window) is None


def test_virtual_loss_cycle_blocks_and_settles():
    """Registra sombra virtual, contabiliza loss/win e libera Demo ao atingir N."""
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.51, 0.51, 0.49, 0.51, 1.0, {}, "laya@rev", "sig")
    orch_off = SimpleNamespace(config={"laya": {}}, logger=MagicMock(), anchor="R_10")
    settle_pending_virtual_loss(orch_off, SimpleNamespace(epoch=600, close=100.0))
    assert virtual_loss_blocks_order(orch_off, decision, SimpleNamespace(epoch=600, close=100.0)) is False

    orch = SimpleNamespace(
        config={"laya": {"virtual_loss": {"enabled": True, "threshold": 2, "mode": "consecutive"}}},
        logger=MagicMock(),
        anchor="R_10",
    )
    assert virtual_loss_blocks_order(orch, decision, SimpleNamespace(epoch=300, close=100.0)) is True
    settle_pending_virtual_loss(orch, SimpleNamespace(epoch=600, close=99.0))
    assert orch._virtual_loss_state.losses == 1
    orch_fresh = SimpleNamespace(
        config={"laya": {"virtual_loss": {"enabled": True, "threshold": 2, "mode": "consecutive"}}},
        logger=MagicMock(),
        anchor="R_10",
    )
    settle_pending_virtual_loss(orch_fresh, SimpleNamespace(epoch=300, close=100.0))
    assert not hasattr(orch_fresh, "_virtual_loss_state")
    assert virtual_loss_blocks_order(orch, decision, SimpleNamespace(epoch=600, close=99.0)) is True
    settle_pending_virtual_loss(orch, SimpleNamespace(epoch=900, close=98.0))
    assert orch._virtual_loss_state.losses == 2
    assert virtual_loss_blocks_order(orch, decision, SimpleNamespace(epoch=900, close=98.0)) is False
    settle_pending_virtual_loss(orch, SimpleNamespace(epoch=1200, close=99.0))
    assert orch._virtual_loss_state.losses == 2


def test_record_study_cycle_binds_contract_observer(monkeypatch):
    """Vincula contrato demo-live confirmado ao observador paralelo sem bloquear."""
    from src.application.services.orchestrator.laya_study_cycle import record_study_cycle

    observer = SimpleNamespace(bind=MagicMock(return_value="coro"))
    spawned = []
    monkeypatch.setattr(
        "src.application.services.orchestrator.laya_study_cycle.spawn_background",
        lambda orch, coro, name: spawned.append((coro, name)),
    )
    orch = SimpleNamespace(
        config={
            "laya": {"execution_mode": "demo_probe"},
            "data_handler": {"micro_granularity": 60},
            "risk_management": {"params": {"duration": 1}},
        },
        logger=MagicMock(),
        _contract_observer=observer,
    )
    record_study_cycle(orch, 1260, "filled", 777, study_id="demo-live")
    observer.bind.assert_called_once_with(1260, 777)
    assert spawned == [("coro", "shadow-link")]


def test_virtual_loss_demo_corte_leve():
    """Bloqueia entrada Demo abaixo de demo_min_probability preservando losses."""
    weak = LayaDecision("R_10", TradeDirection.CALL, 0.505, 0.505, 0.495, 0.505, 1.0, {}, "laya@rev", "sig")
    strong = LayaDecision("R_10", TradeDirection.CALL, 0.515, 0.515, 0.485, 0.515, 1.0, {}, "laya@rev", "sig")
    orch = SimpleNamespace(
        config={
            "data_handler": {"micro_granularity": 60},
            "laya": {
                "virtual_loss": {"enabled": True, "threshold": 1, "mode": "consecutive", "demo_min_probability": 0.51}
            },
        },
        logger=MagicMock(),
        anchor="R_10",
    )
    assert virtual_loss_blocks_order(orch, weak, SimpleNamespace(epoch=60, close=100.0)) is True
    settle_pending_virtual_loss(orch, SimpleNamespace(epoch=120, close=99.0))
    assert virtual_loss_blocks_order(orch, weak, SimpleNamespace(epoch=120, close=99.0)) is True
    assert orch._virtual_loss_state.losses == 1 and orch._virtual_loss_state.pending is None
    assert virtual_loss_blocks_order(orch, strong, SimpleNamespace(epoch=120, close=99.0)) is False
    bm = MagicMock()
    orch.business_instrumentor = bm
    orch._virtual_loss_state = VirtualLossState(losses=0, period_seconds=60)
    assert virtual_loss_blocks_order(orch, weak, SimpleNamespace(epoch=180, close=99.0)) is True
    bm.record_cycle.assert_called_with("R_10", is_execution=False, reason="gate_virtual_2_2")
    orch._virtual_loss_state = VirtualLossState(losses=1, period_seconds=60)
    assert virtual_loss_blocks_order(orch, weak, SimpleNamespace(epoch=180, close=99.0)) is True
    bm.record_cycle.assert_called_with("R_10", is_execution=False, reason="demo_corte_leve")
