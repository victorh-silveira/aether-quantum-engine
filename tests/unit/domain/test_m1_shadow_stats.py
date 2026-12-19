"""Verifica janelas, purga e comparações pareadas."""

from src.domain.m1_shadow_stats import report


_DAY = 1440
_SIZE = 57 * _DAY


def test_invalid_series() -> None:
    """Recusa séries incompletas, desalinhadas ou com minutos inválidos."""
    for times in ([], [60, 60], [60, 180], [60, 120], [61]):
        profits = {"laya": [1.0] * len(times)}
        assert report(profits, times)["status"] == "inconclusivo"
    assert report({}, [0])["status"] == "inconclusivo"
    assert report({"laya": []}, [0])["status"] == "inconclusivo"


def test_utc_windows() -> None:
    """Ignora prefixo e purga, barra queda de entradas e exige replicação."""
    times = list(range(-60, _SIZE * 60, 60))
    profit = [-100.0] + [2.0] * (28 * _DAY) + [-100.0] * _DAY + [2.0] * (28 * _DAY)
    result = report(
        {
            "laya": [1.0] * len(times),
            "better": profit,
            "fewer": [2.0, 0.0] + profit[2:],
            "worse": profit[: -28 * _DAY] + [-1.0] * (28 * _DAY),
        },
        times,
    )
    assert result["candidates"] == ["better"]
    assert result["status"] == "evidencia_positiva"
    assert result["windows"][1]["start"] == 29 * 86400
    assert result["windows"][0]["models"]["better"]["delta_ci95"] == [1.0, 1.0]
    assert report({"laya": profit}, times)["status"] == "inconclusivo"
