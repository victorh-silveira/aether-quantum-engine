"""Modelos M1 ajustados exclusivamente sobre uma janela já liquidada."""

from collections import Counter
from collections.abc import Callable, Sequence
from math import exp, floor, fsum, log, sumprod


type Features = tuple[float, ...]
type History = Sequence[tuple[Features, int]]
type Probability = tuple[float, float]
type Predictor = Callable[[Features], Probability]
type Forecast = dict[str, Probability]


def _softmax(call: float, put: float, tie: float = 0.0) -> Probability:
    """Normaliza três classes preservando a massa do empate."""
    peak = max(call, put, tie)
    up, down = exp(call - peak), exp(put - peak)
    total = up + down + exp(tie - peak)
    return up / total, down / total


def _logistic(history: History) -> Predictor:
    """Ajusta regressão multinomial L2 com empate como referência."""
    rows = [(1.0, *x) for x, _ in history]
    columns = tuple(zip(*rows, strict=True))
    size = len(rows)
    rate = 1.8 / max(sumprod(row, row) for row in rows)
    counts = Counter(target for _, target in history)
    weights = [[log((counts[label] + 0.5) / (counts[0] + 0.5)), *([0.0] * (len(columns) - 1))] for label in (1, -1)]
    for _ in range(24):
        predictions = [_softmax(sumprod(weights[0], row), sumprod(weights[1], row)) for row in rows]
        for index, label in enumerate((1, -1)):
            errors = [(target == label) - probs[index] for (_, target), probs in zip(history, predictions, strict=True)]
            for i, column in enumerate(columns):
                penalty = 0.01 * weights[index][i] if i else 0.0
                weights[index][i] += rate * (sumprod(errors, column) / size - penalty)

    def predict(x: Features) -> Probability:
        """Calcula as probabilidades direcionais."""
        row = (1.0, *x)
        return _softmax(sumprod(weights[0], row), sumprod(weights[1], row))

    return predict


def _gaussian(history: History) -> Predictor:
    """Estima Naive Bayes gaussiano com piso de variância."""
    params: list[tuple[float, list[tuple[float, float]]]] = []
    for label in (1, -1, 0):
        rows = [x for x, target in history if target == label]
        stats = []
        for column in zip(*rows, strict=True):
            mean = fsum(column) / len(rows)
            variance = fsum((v - mean) ** 2 for v in column) / len(rows)
            stats.append((mean, max(variance, 0.001)))
        params.append((log(len(rows)) if rows else -float("inf"), stats))

    def predict(x: Features) -> Probability:
        """Combina as densidades condicionais das três classes."""
        scores = [
            prior - 0.5 * fsum(log(var) + (x[i] - mean) ** 2 / var for i, (mean, var) in enumerate(stats))
            for prior, stats in params
        ]
        return _softmax(scores[0], scores[1], scores[2])

    return predict


def _bucket(x: Features) -> tuple[bool, int]:
    """Agrupa pelo lado líder e por faixas de cinco pontos percentuais."""
    return x[0] >= x[1], min(19, floor(max(x[:2]) * 20))


def fit_models(history: History, days: list[int]) -> Callable[[Features], Forecast]:
    """Ajusta modelos com dias UTC alinhados e rótulos alta 1, queda -1, empate 0."""
    support: dict[tuple[bool, int], list[int]] = {}
    for (x, _), day in zip(history, days, strict=True):
        support.setdefault(_bucket(x), []).append(day)
    eligible = {key for key, dates in support.items() if len(dates) >= 200 and len(set(dates)) >= 14}
    if not history:
        return lambda _: {}
    logistic = _logistic(history)
    gaussian = _gaussian(history)
    calibrated = _logistic([(x[:2], target) for x, target in history])

    def predict(x: Features) -> Forecast:
        """Retorna P(CALL) e P(PUT) sem atualizar os parâmetros."""
        result = {"logistic_l2": logistic(x), "gaussian_nb": gaussian(x)}
        if _bucket(x) in eligible:
            result["laya_calibrated"] = calibrated(x[:2])
        return result

    return predict
