"""Valida rubrica contratual sem alterar a sessão original."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.infrastructure.inference import laya_decision_adapter as adapter


@pytest.mark.asyncio
async def test_contract(monkeypatch):
    """Mantém as duas ordens e isola os metadados originais."""
    agent = Mock()
    agent.system_one.side_effect = [
        {
            "probabilities": {"direction": {"CALL": score, "PUT": 1 - score}},
            "usage": {"truncated": False, "state_tokens": 23, "state_tokens_dropped": 0},
        }
        for score in [0.8, 0.4]
    ]
    states = []

    def encode(_, state, questions):
        states.append((state, questions))
        return "{}", 123, "sig"

    monkeypatch.setattr(adapter, "encode_laya_context", encode)
    engine = adapter.LayaDecisionAdapter(agent=agent)
    candle = SimpleNamespace(epoch=60, open=100, high=102, low=100, close=101)
    decision = await engine.decide_contract(
        "R_10", [candle], {"atr_14": 1}, {"data_handler": {"micro_granularity": 60}}
    )
    assert decision.prob_call == pytest.approx(0.6)
    assert decision.indicators["order_gap"] == pytest.approx(0.4)
    assert [next(iter(q["direction"]["criteria"])) for _, q in states] == ["CALL", "PUT"]
    assert states[0][0] == states[1][0]
    assert "60" in states[0][1]["direction"]["instructions"]
    assert engine.model_version == engine.model_id


@pytest.mark.parametrize("rubric", [adapter.laya_questions(60), adapter.contract_questions()])
def test_ordem_e_reversivel_no_texto_e_nas_opcoes(rubric):
    """As duas ordens têm a mesma interpretação e invertem apenas a apresentação."""
    reverse = adapter.reverse_direction_questions(rubric)
    original = rubric["direction"]
    inverted = reverse["direction"]
    assert list(original["criteria"]) == ["CALL", "PUT"]
    assert list(inverted["criteria"]) == ["PUT", "CALL"]
    assert original["criteria"] == inverted["criteria"]
    assert "lower (PUT) or higher (CALL)" in inverted["instructions"]
    restored = adapter.reverse_direction_questions(reverse)
    assert restored == rubric
    assert list(restored["direction"]["criteria"]) == ["CALL", "PUT"]


def test_agregacao_ignora_ordem_das_chaves_e_das_passadas():
    """A média dos scores usa os lados sem depender da ordem de serialização."""
    call_first = {"probabilities": {"direction": {"CALL": 0.8, "PUT": 0.2}}}
    put_first = {"probabilities": {"direction": {"PUT": 0.6, "CALL": 0.4}}}
    result = adapter.average_symmetric_probs(call_first, put_first, {})
    assert result == adapter.average_symmetric_probs(put_first, call_first, {})
    assert result[0].name == "CALL"
    assert result[1:3] == pytest.approx((0.6, 0.4))


def test_inversao_preserva_metadado_de_instrucao_nao_textual():
    original = {"direction": {"instructions": None, "criteria": {"CALL": "C", "PUT": "P"}}}
    result = adapter.reverse_direction_questions(original)
    assert result["direction"]["instructions"] is None
    assert list(result["direction"]["criteria"]) == ["PUT", "CALL"]
