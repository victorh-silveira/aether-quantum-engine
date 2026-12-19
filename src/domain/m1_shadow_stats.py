"""Avaliação pareada M1 por dias UTC inteiros, sem promoção automática."""

from hashlib import shake_256
from math import fsum, isfinite
from statistics import fmean, quantiles
from typing import TypedDict


_MINUTES = 1440
_DAY = 86400
_LENGTH = 28 * _MINUTES


class Metrics(TypedDict):
    """Retorno por ciclo, diferença contra Laya e intervalos percentis."""

    entries: int
    mean: float
    ci95: list[float]
    delta: float
    delta_ci95: list[float]


class Window(TypedDict):
    """Janela UTC com fim exclusivo."""

    start: int
    end: int
    models: dict[str, Metrics]


class Report(TypedDict):
    """Evidência estatística sem autorização operacional."""

    status: str
    windows: list[Window]
    candidates: list[str]


def _interval(samples: list[float]) -> list[float]:
    """Extrai os percentis 2,5 e 97,5 por interpolação linear."""
    cuts = quantiles(samples, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def _draw(seed: int, start: int, index: int) -> list[int]:
    """Sorteia 28 dias com reposição, descartando bytes que causariam viés modular."""
    stream = shake_256(f"{seed}/{start}/{index}".encode())
    size = 28
    while True:
        days = [v % 28 for v in stream.digest(size) if v < 252]
        if len(days) >= 28:
            return days[:28]
        size *= 2


def _window(profits: dict[str, list[float]], offset: int, start: int, seed: int) -> Window:
    """Reamostra os mesmos dias com reposição para todos os modelos."""
    draws = [_draw(seed, start, i) for i in range(2000)]
    values = {name: series[offset : offset + _LENGTH] for name, series in profits.items()}
    daily = {
        name: [fsum(series[i : i + _MINUTES]) / _MINUTES for i in range(0, _LENGTH, _MINUTES)]
        for name, series in values.items()
    }
    means = {name: [fmean(days[i] for i in draw) for draw in draws] for name, days in daily.items()}
    metrics: dict[str, Metrics] = {}
    for name, days in daily.items():
        paired = [a - b for a, b in zip(means[name], means["laya"], strict=True)]
        metrics[name] = {
            "entries": sum(v != 0 for v in values[name]),
            "mean": fmean(days),
            "ci95": _interval(means[name]),
            "delta": fmean(days) - fmean(daily["laya"]),
            "delta_ci95": _interval(paired),
        }
    return {"start": start, "end": start + 28 * _DAY, "models": metrics}


def _positive(window: Window, name: str) -> bool:
    """Exige dois limites inferiores positivos e preservação das entradas."""
    model = window["models"][name]
    return (
        model["ci95"][0] > 0 and model["delta_ci95"][0] > 0 and model["entries"] >= window["models"]["laya"]["entries"]
    )


def report(profits: dict[str, list[float]], boundaries: list[int]) -> Report:
    """Avalia dois blocos de 28 dias com purga de um dia e zero para abstenção."""
    empty: Report = {"status": "inconclusivo", "windows": [], "candidates": []}
    if not boundaries or "laya" not in profits or boundaries[0] % 60:
        return empty
    if any(t != boundaries[0] + i * 60 for i, t in enumerate(boundaries)):
        return empty
    if any(len(v) != len(boundaries) or not all(map(isfinite, v)) for v in profits.values()):
        return empty
    offset = (-boundaries[0] % _DAY) // 60
    if len(boundaries) < offset + 57 * _MINUTES:
        return empty
    windows = [_window(profits, i, boundaries[i], 1729) for i in (offset, offset + 29 * _MINUTES)]
    candidates = sorted(name for name in profits if name != "laya" and all(_positive(w, name) for w in windows))
    return {
        "status": "evidencia_positiva" if candidates else "inconclusivo",
        "windows": windows,
        "candidates": candidates,
    }
