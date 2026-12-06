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
    ("call", "put", "bb", "threshold", "initial", "expected"),
    [
        (0.501, 0.499, 0.90, 0.10, "CALL", "PUT"),
        (0.499, 0.501, 0.10, 0.10, "PUT", "CALL"),
        (0.5005, 0.4995, 0.90, 0.10, "CALL", None),
        (0.4995, 0.5005, 0.10, 0.10, "PUT", None),
        (0.501, 0.499, 0.10, 0.10, "CALL", "CALL"),
        (0.499, 0.501, 0.90, 0.10, "PUT", "PUT"),
        (0.499, 0.501, 0.50, 0.10, "CALL", "PUT"),
        (0.50, 0.50, 0.10, 0.10, "PUT", "PUT"),
        (0.51, 0.49, float("nan"), 0.10, "CALL", None),
    ],
)
def test_bollinger_consensus_preserves_probabilities(call, put, bb, threshold, initial, expected):
    decision = LayaDecision("R_10", TradeDirection[initial], max(call, put), call, put, 0.5, 10, {})
    select, _ = bollinger_consensus(decision, bb, threshold)
    if expected is None:
        assert select is None
    else:
        assert select.direction.name == expected
        assert (select.prob_call, select.prob_put) == (call, put)
        assert select.probability == (call if expected == "CALL" else put)
