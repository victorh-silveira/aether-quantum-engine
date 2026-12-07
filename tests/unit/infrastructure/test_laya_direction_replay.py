"""Verifica a comparação direcional pareada sem seleção por score."""

import pytest

from tools.laya_direction_replay import summarize


def test_direction_replay_counts_flips_and_draws():
    """Um empate não vira CALL nem PUT, e as inversões contam nos dois sentidos."""
    report = summarize(
        [
            (300, 1.0, ("PUT", 0.40), ("CALL", 0.60)),
            (600, -1.0, ("PUT", 0.40), ("CALL", 0.60)),
            (900, -1.0, ("PUT", 0.30), ("PUT", 0.30)),
            (1200, 0.0, ("PUT", 0.30), ("CALL", 0.70)),
        ],
        300,
        1500,
    )
    assert report["empates"] == 1
    assert report["alvo"] == {"CALL": 1, "PUT": 2}
    assert report["ic95_delta_acuracia"] is None
    assert report["corrigidos"] == report["degradados"] == 1
    assert report["variantes"]["nova"]["acuracia"] == pytest.approx(2 / 3)
    assert report["variantes"]["nova"]["acertos_por_lado"] == {"CALL": 1, "PUT": 1}
