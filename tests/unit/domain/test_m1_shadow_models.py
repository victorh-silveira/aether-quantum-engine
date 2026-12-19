"""Verifica previsões M1 com histórico sintético."""

import pytest

from src.domain.m1_shadow_models import fit_models


_UP = (0.55, 0.45, 1.0)
_DOWN = (0.45, 0.55, -1.0)


def test_support() -> None:
    """Isola dias, lado, faixa e contagem mínima."""
    history = [(_UP, 1)] * 200
    days = [i % 14 for i in range(200)]
    key = "laya_calibrated"
    assert key not in fit_models(history, [0] * 200)(_UP)
    assert key not in fit_models(history[:-1], days[:-1])(_UP)
    predict = fit_models(history, days)
    assert key not in predict(_DOWN)
    assert key not in predict((0.60, 0.40, 1.0))
    assert predict(_UP)[key][0] > 0.5


def test_direction_and_ties() -> None:
    """Preserva probabilidade de empate e aprende sinais opostos."""
    history = [(_UP, 1), (_DOWN, -1), ((0.5, 0.5, 0.0), 0)] * 200
    predict = fit_models(history, list(range(len(history))))
    for model in ("logistic_l2", "gaussian_nb", "laya_calibrated"):
        assert predict(_UP)[model][0] > predict(_UP)[model][1]
        assert predict(_DOWN)[model][1] > predict(_DOWN)[model][0]
        assert sum(predict((0.5, 0.5, 0.0))[model]) < 1


def test_empty_and_invalid() -> None:
    """Abstém-se sem dados e rejeita desalinhamento."""
    assert fit_models([], [])(_UP) == {}
    with pytest.raises(ValueError):
        fit_models([(_UP, 1)], [])


def test_empate_ausente_no_ajuste() -> None:
    """Uma classe ausente não pode receber um terço da massa por inicialização."""
    history = [(_UP, 1), (_UP, -1)] * 500
    predict = fit_models(history, [i % 14 for i in range(1000)])
    for model in ("logistic_l2", "laya_calibrated"):
        assert sum(predict(_UP)[model]) > 0.99
