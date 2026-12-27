"""Testes de integracao em runtime do FeatureVector, hashes e veto estruturado de schema."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import trading_cycle_entry as cycle
from src.application.services.orchestrator.cycle_indicators_logger import log_laya_cycle_decision
from src.application.services.orchestrator.unified_shadow_engine import ShadowBoundaryEvent
from src.domain.features.builder import compute_feature_vector
from src.domain.features.feature_vector import FEATURE_VERSION
from src.domain.models.market_data import Candle
from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter
from src.infrastructure.inference.rubric_config import load_rubric_config


def _candles(n: int = 60) -> list[Candle]:
    return [
        Candle(
            symbol="R_10",
            time=1_764_000_000 - (n - i) * 60,
            epoch=1_764_000_000 - (n - i) * 60,
            open=100.0 + i * 0.1,
            high=100.2 + i * 0.1,
            low=99.9 + i * 0.1,
            close=100.1 + i * 0.1,
        )
        for i in range(n)
    ]


@pytest.mark.asyncio
async def test_laya_adapter_emits_feature_and_rubric_hashes() -> None:
    """Garante que LayaDecisionAdapter propaga feature_version, rubric_version e hashes."""
    candles = _candles(60)
    fv = compute_feature_vector(candles)
    rubric_cfg = load_rubric_config()

    fake_agent = MagicMock()
    fake_agent.cfg = {"head_max_len": 192}
    fake_agent.tok = MagicMock()
    fake_agent.model.encoder.config.max_position_embeddings = 2048
    fake_agent.system_one.return_value = {
        "answers": {"direction": {"probabilities": {"CALL": 0.6, "PUT": 0.4}, "confidence": 0.6}},
        "usage": {"truncated": False, "state_tokens": 120, "state_tokens_dropped": 0},
    }
    adapter = LayaDecisionAdapter(agent=fake_agent)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "src.infrastructure.inference.laya_decision_adapter.encode_laya_context",
            lambda _a, _s, _q: ("{}", 200, "sig123"),
        )
        decision = await adapter.decide("R_10", fv_candles := candles, fv, {"data_handler": {"micro_granularity": 60}})

    assert len(fv_candles) == 60
    assert decision.feature_version == FEATURE_VERSION
    assert decision.feature_hash == fv.feature_hash()
    assert decision.rubric_hash == rubric_cfg.rubric_hash
    assert decision.rubric_version != ""

    event = ShadowBoundaryEvent(
        boundary_epoch=1_764_000_000,
        symbol="R_10",
        payout_net_call=0.78,
        payout_net_put=0.78,
        probabilities_by_policy={},
        feature_version=decision.feature_version,
        rubric_version=decision.rubric_version,
        feature_hash=decision.feature_hash,
        rubric_hash=decision.rubric_hash,
    )
    assert event.feature_version == FEATURE_VERSION
    assert event.rubric_hash == rubric_cfg.rubric_hash

    orch = SimpleNamespace(config={}, logger=MagicMock(), _active_cycle_id=1)
    log_laya_cycle_decision(orch, fv, decision)
    assert orch.logger.debug.call_count >= 1


@pytest.mark.asyncio
async def test_trading_cycle_entry_vetoes_feature_schema_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Veta ciclo de forma estruturada quando FeatureVector falha na validacao."""
    boundary = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: boundary + 1)
    monkeypatch.setattr(
        cycle, "compute_indicators", lambda *_: SimpleNamespace(to_dict=lambda: {"ema_20": float("nan")})
    )
    orch = SimpleNamespace(
        config={"laya": {"execution_mode": "demo_probe"}},
        anchor="R_10",
        logger=MagicMock(),
        laya=SimpleNamespace(decide=AsyncMock()),
    )
    candles = [SimpleNamespace(epoch=boundary - 300, close=100.0)]
    assert not await cycle._execute_laya_cycle(orch, candles)
    orch.laya.decide.assert_not_awaited()
    assert orch._laya_veto_reason == "feature_schema_invalido"


@pytest.mark.asyncio
async def test_trading_cycle_entry_without_runtime_instrumentor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cobre ramo de telemetria quando business_instrumentor nao possui runtime."""
    from src.domain.features.schema import LEGACY_TO_SEMANTIC
    from src.domain.models.laya_decision import LayaDecision
    from src.domain.models.trade import TradeDirection
    from src.infrastructure.handlers.trade_handler_errors import SignalExpiredError
    from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence

    boundary = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: boundary + 1)
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.65, 0.65, 0.35, 0.65, 1, {})
    snapshot = SimpleNamespace(to_dict=lambda: dict.fromkeys(LEGACY_TO_SEMANTIC, 1.0), atr_14=1.0)
    monkeypatch.setattr(cycle, "compute_indicators", lambda *_: snapshot)
    monkeypatch.setattr(cycle.laya_cycle_audit, "apply_demo_decision_policy", lambda *a: (decision, None))
    monkeypatch.setattr(cycle, "log_laya_cycle_decision", MagicMock())
    monkeypatch.setattr(cycle, "log_laya_cycle_sizing", MagicMock())
    monkeypatch.setattr(cycle, "evaluate_laya_skip", lambda *a, **k: SimpleNamespace(should_skip=False, reason="ok"))
    monkeypatch.setattr(cycle, "study_evidence", lambda *_: LayaStudyEvidence("estudo", "demo", "modelo", "demo_probe"))
    monkeypatch.setattr(
        cycle, "quote_laya_sizing", AsyncMock(return_value=SimpleNamespace(stake=1.0, edge=0.0, payout_rate=0.78))
    )
    orch = SimpleNamespace(
        config={"laya": {"execution_mode": "demo_probe"}, "risk_management": {"params": {"min_payout_rate": 0.0}}},
        anchor="R_10",
        logger=MagicMock(),
        laya=SimpleNamespace(decide=AsyncMock(return_value=decision)),
        state=SimpleNamespace(balance=100.0),
        executor=SimpleNamespace(execute_laya_order=AsyncMock(side_effect=SignalExpiredError())),
        business_instrumentor=SimpleNamespace(record_inference_radar=MagicMock(), record_cycle=MagicMock()),
    )
    candles = [SimpleNamespace(epoch=boundary - 300, close=100.0)]
    assert not await cycle._execute_laya_cycle(orch, candles)
    assert orch.business_instrumentor.record_inference_radar.call_count == 2


@pytest.mark.asyncio
async def test_laya_adapter_preserves_canonical_dict_without_neutral_defaults() -> None:
    """Garante que dict canonico preserva valores semanticos reais e rejeita payload incompleto."""
    from src.domain.features.feature_vector import FeatureSchemaError

    candles = _candles(60)
    fv = compute_feature_vector(candles)
    canon = fv.to_canonical_dict()
    canon["rsi_4"] = 73.5
    canon["ema_3"] = 101.25

    fake_agent = MagicMock()
    fake_agent.cfg = {"head_max_len": 192}
    fake_agent.tok = MagicMock()
    fake_agent.model.encoder.config.max_position_embeddings = 2048
    fake_agent.system_one.return_value = {
        "answers": {"direction": {"probabilities": {"CALL": 0.62, "PUT": 0.38}, "confidence": 0.62}},
        "usage": {"truncated": False, "state_tokens": 120, "state_tokens_dropped": 0},
    }
    adapter = LayaDecisionAdapter(agent=fake_agent)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "src.infrastructure.inference.laya_decision_adapter.encode_laya_context",
            lambda _a, _s, _q: ("{}", 200, "sig_canon"),
        )
        decision = await adapter.decide("R_10", candles, canon, {"data_handler": {"micro_granularity": 60}})
        assert decision.indicators["rsi_4"] == 73.5
        assert decision.indicators["ema_3"] == 101.25
        with pytest.raises(FeatureSchemaError, match="ausentes em modo estrito"):
            await adapter.decide("R_10", candles, {"ema_3": 101.25}, {"data_handler": {"micro_granularity": 60}})


@pytest.mark.asyncio
async def test_trading_cycle_entry_to_laya_adapter_real_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Integra _execute_laya_cycle com compute_indicators e LayaDecisionAdapter reais."""
    candles = _candles(60)
    boundary = candles[-1].epoch + 60
    expected_fv = compute_feature_vector(candles, {"data_handler": {"micro_granularity": 60}})
    rubric_cfg = load_rubric_config()

    fake_agent = MagicMock()
    fake_agent.cfg = {"head_max_len": 192}
    fake_agent.tok = MagicMock()
    fake_agent.model.encoder.config.max_position_embeddings = 2048
    fake_agent.system_one.return_value = {
        "answers": {"direction": {"probabilities": {"CALL": 0.61, "PUT": 0.39}, "confidence": 0.61}},
        "usage": {"truncated": False, "state_tokens": 120, "state_tokens_dropped": 0},
    }
    adapter = LayaDecisionAdapter(agent=fake_agent)
    monkeypatch.setattr("time.time", lambda: boundary + 1.0)
    monkeypatch.setattr(
        "src.infrastructure.inference.laya_decision_adapter.encode_laya_context",
        lambda _a, _s, _q: ("{}", 200, "sig_real"),
    )

    recorded: list[object] = []
    orch = SimpleNamespace(
        config={
            "data_handler": {"micro_granularity": 60},
            "laya": {"execution_mode": "shadow", "indicators": {"bars_window": 250}},
        },
        anchor="R_10",
        logger=MagicMock(),
        laya=adapter,
        state=SimpleNamespace(balance=1000.0),
    )
    monkeypatch.setattr(cycle, "m1_shadow", SimpleNamespace(capture=AsyncMock()))
    orig_log_decision = cycle.log_laya_cycle_decision

    def _capture_decision(o, snap, dec):
        recorded.append(dec)
        return orig_log_decision(o, snap, dec)

    monkeypatch.setattr(cycle, "log_laya_cycle_decision", _capture_decision)
    assert not await cycle._execute_laya_cycle(orch, candles)
    assert len(recorded) == 1
    dec = recorded[0]
    assert dec.indicators["rsi_4"] == pytest.approx(expected_fv.rsi_4)
    assert dec.indicators["ema_3"] == pytest.approx(expected_fv.ema_3)
    assert dec.indicators["adx_8"] == pytest.approx(expected_fv.adx_8)
    assert dec.feature_version == FEATURE_VERSION
    assert dec.feature_hash == expected_fv.feature_hash()
    assert dec.rubric_hash == rubric_cfg.rubric_hash
