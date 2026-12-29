"""Testes unitarios da inferencia com espelhamento de polaridade no Laya."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter


class _FakeTok:
    cls_token_id = 1
    sep_token_id = 2
    mask_token_id = 3


class _FakeAgent:
    def __init__(self, responses: list[tuple[float, float]]) -> None:
        self.tok = _FakeTok()
        self.cfg = {"head_max_len": 192}
        self.model = SimpleNamespace(encoder=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4096)))
        self._responses = list(responses)
        self.calls = 0

    def system_one(self, context: str, questions: dict, max_len: int = 0) -> dict:
        p_call, p_put = self._responses[self.calls]
        self.calls += 1
        return {
            "answers": {"direction": {"probabilities": {"CALL": p_call, "PUT": p_put}, "answer_confidence": 0.55}},
            "usage": {"truncated": False, "state_tokens": 32, "state_tokens_dropped": 0},
        }


def _candles(count: int = 60) -> list[Candle]:
    return [
        Candle(
            "R_10",
            5000.0 + i * 0.1,
            5000.5 + i * 0.1,
            4999.5 + i * 0.1,
            5000.2 + i * 0.1,
            datetime.fromtimestamp(1798400000 + i * 60, tz=UTC),
            1798400000 + i * 60,
        )
        for i in range(count)
    ]


def test_polarity_symmetric_executa_quatro_passadas_e_neutraliza_vies(monkeypatch):
    """Com `polarity_symmetric=True`, executa serie original e espelhada (4 passadas)."""
    monkeypatch.setattr(
        "src.infrastructure.inference.laya_decision_adapter.encode_laya_context", lambda a, s, q: ("ctx", 20, "s")
    )
    candles = _candles(60)
    ind = compute_indicators(candles).to_dict()
    agent = _FakeAgent([(0.56, 0.44), (0.56, 0.44), (0.56, 0.44), (0.56, 0.44)])
    adapter = LayaDecisionAdapter(agent=agent, context_candles=6)
    dec = adapter._predict_sync("R_10", candles, ind, {"laya": {"polarity_symmetric": True}})
    assert agent.calls == 4
    assert dec.prob_call == 0.5 and dec.prob_put == 0.5
    assert dec.direction is TradeDirection.CALL


def test_polarity_symmetric_desligado_mantem_duas_passadas(monkeypatch):
    """Com `polarity_symmetric=False`, mantem apenas as duas passadas padrao."""
    monkeypatch.setattr(
        "src.infrastructure.inference.laya_decision_adapter.encode_laya_context", lambda a, s, q: ("ctx", 20, "s")
    )
    candles = _candles(60)
    ind = compute_indicators(candles).to_dict()
    agent = _FakeAgent([(0.58, 0.42), (0.54, 0.46)])
    adapter = LayaDecisionAdapter(agent=agent, context_candles=6)
    dec = adapter._predict_sync("R_10", candles, ind, {"laya": {"polarity_symmetric": False}})
    assert agent.calls == 2
    assert round(dec.prob_call, 2) == 0.56
