"""Valida as comparações pareadas de frequência e viabilidade econômica."""

import pytest

from tools.laya_frequency_replay import evaluate


def test_lower_cutoff_respects_the_break_even_of_each_payout():
    """Reduzir o corte só cria entrada quando o payout sustenta edge positivo."""
    rows = [
        (300, 0.553, False, (False, True, False, False, False)),
        (600, 0.600, True, (True, True, True, False, False)),
        (900, 0.580, False, (False, False, True, False, True)),
    ]
    report = evaluate(rows, 300, 1200)
    assert report["0.78"]["corte_55"]["resultado"]["adicionados"] == 0
    assert report["0.82"]["corte_55"]["resultado"]["adicionados"] == 1
    assert report["0.78"]["sem_doji"]["resultado"]["adicionados"] == 1
    assert report["0.78"]["sem_doji"]["resultado"]["pnl_unidades"] == pytest.approx(-0.22)
    assert report["0.78"]["veto_contraimpulso"]["resultado"]["retirados"] == 1
