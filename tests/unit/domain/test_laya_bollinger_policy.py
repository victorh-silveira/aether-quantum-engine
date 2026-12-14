"""Valida as fronteiras simétricas da regra candidata."""

import pytest

from src.domain.models.laya_decision import LayaDecision
from src.domain.models.trade import TradeDirection
from src.domain.services.laya_bollinger_policy import bollinger_consensus


def test_demo_veto_blocks_only_the_lower_band_inversion():
    """Preserva maioria CALL no extremo inferior e inversão no extremo superior."""
    put = LayaDecision("R_10", TradeDirection.PUT, 0.501, 0.499, 0.501, 0.5, 10, {})
    call = put.inverted()
    assert bollinger_consensus(put, 0.05, 0.05, veto_lower_inversion=True) == (None, "minoria_inferior_vetada")
    assert bollinger_consensus(call, 0.05, 0.05, veto_lower_inversion=True) == (call, "maioria_bollinger")
    selected, reason = bollinger_consensus(call, 0.95, 0.05, veto_lower_inversion=True)
    assert selected.direction is TradeDirection.PUT
    assert reason == "minoria_bollinger"


@pytest.mark.parametrize(
    ("call", "put", "bb", "threshold", "initial", "expected", "expected_reason"),
    [
        (0.501, 0.499, 0.90, 0.10, "CALL", "PUT", "minoria_bollinger"),
        (0.499, 0.501, 0.10, 0.10, "PUT", "CALL", "minoria_bollinger"),
        (0.5005, 0.4995, 0.90, 0.10, "CALL", None, "conflito_bollinger"),
        (0.4995, 0.5005, 0.10, 0.10, "PUT", None, "conflito_bollinger"),
        (0.501, 0.499, 0.10, 0.10, "CALL", "CALL", "maioria_bollinger"),
        (0.499, 0.501, 0.90, 0.10, "PUT", "PUT", "maioria_bollinger"),
        (0.499, 0.501, 0.50, 0.10, "CALL", "PUT", "maioria_interior"),
        (0.50, 0.50, 0.10, 0.10, "PUT", "PUT", "desempate_laya"),
        (0.51, 0.49, float("nan"), 0.10, "CALL", None, "bollinger_invalido"),
        (0.51, 0.49, 0.50, 0.0, "CALL", None, "bollinger_invalido"),
        (0.51, 0.49, 0.50, 0.5, "CALL", None, "bollinger_invalido"),
    ],
)
def test_bollinger_consensus_preserves_probabilities(call, put, bb, threshold, initial, expected, expected_reason):
    decision = LayaDecision("R_10", TradeDirection[initial], max(call, put), call, put, 0.5, 10, {})
    select, reason = bollinger_consensus(decision, bb, threshold)
    assert reason == expected_reason
    if expected is None:
        assert select is None
    else:
        assert select.direction.name == expected
        assert (select.prob_call, select.prob_put) == (call, put)
        assert select.probability == (call if expected == "CALL" else put)
