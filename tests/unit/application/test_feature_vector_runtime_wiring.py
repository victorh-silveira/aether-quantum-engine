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
    from src.domain.models.laya_decision import LayaDecision
    from src.domain.models.trade import TradeDirection
    from src.infrastructure.handlers.trade_handler_errors import SignalExpiredError
    from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence

    boundary = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: boundary + 1)
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.65, 0.65, 0.35, 0.65, 1, {})
    snapshot = SimpleNamespace(to_dict=lambda: {"close": 100.0}, atr_14=1.0)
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
