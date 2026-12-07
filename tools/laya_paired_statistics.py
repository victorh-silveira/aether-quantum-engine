"""Estatísticas da comparação M5 com reamostragem de dias UTC inteiros."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


BOOTSTRAP_SEED = 1729
BOOTSTRAP_SAMPLES = 2000
BINS = ((0.5, 0.558), (0.558, 0.60), (0.60, 0.65), (0.65, 0.695), (0.695, 1.0))


def ratio(numerator, denominator):
    """Divide vetores, marcando denominadores nulos como estimativas indefinidas."""
    numerator = np.asarray(numerator, dtype=float)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator != 0)


def number(value: float) -> float | None:
    """Mantém a precisão interna e traduz ausências para null no JSON."""
    return float(value) if np.isfinite(value) else None


@dataclass(frozen=True)
class DaySamples:
    """Calendário comum, contagem de dias sorteados e sua ordem em cada réplica."""

    day: np.ndarray
    order: np.ndarray
    counts: np.ndarray

    @classmethod
    def build(cls, epochs: list[int], start: int, end: int) -> DaySamples:
        """Inclui inclusive os dias sem observações nas réplicas de calendário."""
        first = start // 86400
        days = (end - 1) // 86400 - first + 1
        day = np.asarray(epochs) // 86400 - first
        order = np.random.default_rng(BOOTSTRAP_SEED).integers(days, size=(BOOTSTRAP_SAMPLES, days))
        counts = np.zeros_like(order)
        np.add.at(counts, (np.arange(BOOTSTRAP_SAMPLES)[:, None], order), 1)
        return cls(day, order, counts)

    def daily(self, values: np.ndarray) -> np.ndarray:
        """Agrega uma contribuição de cada ciclo nos dias de calendário."""
        return np.bincount(self.day, weights=values, minlength=self.order.shape[1])


def interval(values: np.ndarray, *, enough_days: bool) -> list[float] | None:
    """Calcula o intervalo percentil quando ambos os limites são identificáveis."""
    if not enough_days or not np.isfinite(values).all():
        return None
    return np.quantile(values, [0.025, 0.975]).tolist()


def drawdown(ret: np.ndarray, days: DaySamples) -> tuple[float, np.ndarray]:
    """Preserva a ordem intradia ao remontar trajetórias de P&L acumulado."""
    daily = days.daily(ret)
    hi = np.zeros_like(daily)
    lo = np.zeros_like(daily)
    internal = np.zeros_like(daily)
    for day in range(len(daily)):
        curve = np.r_[0.0, np.cumsum(ret[days.day == day])]
        hi[day], lo[day] = curve.max(), curve.min()
        internal[day] = (np.maximum.accumulate(curve) - curve).max()
    paths = np.vstack((np.arange(len(daily))[None, :], days.order))
    equity = np.zeros(len(paths))
    high = equity.copy()
    loss = equity.copy()
    for block in paths.T:
        loss = np.maximum(loss, np.maximum(internal[block], high - (equity + lo[block])))
        high = np.maximum(high, equity + hi[block])
        equity += daily[block]
    return float(loss[0]), loss[1:]


@dataclass(frozen=True)
class Trades:
    """Exposição por ciclo, resultado com stake unitária e conciliação financeira."""

    observed: np.ndarray
    chosen: np.ndarray
    win: np.ndarray
    score: np.ndarray
    stake: np.ndarray
    profit: np.ndarray

    def evaluate(self, days: DaySamples, shared: np.ndarray) -> tuple[dict, dict]:
        """Resume uma política no subconjunto observável e produz as réplicas pareadas."""
        eligible = shared & self.observed
        taken = eligible & self.chosen
        unit = np.where(taken, self.profit / self.stake, 0.0)
        invested = np.where(taken, self.stake, 0.0)
        pnl = np.where(taken, self.profit, 0.0)
        totals = {
            "ciclos": days.daily(eligible),
            "apostas": days.daily(taken),
            "wins": days.daily(taken & self.win),
            "unidades": days.daily(unit),
            "capital": days.daily(invested),
            "lucro": days.daily(pnl),
        }
        sums = {k: v.sum() for k, v in totals.items()}
        samples = {k: days.counts @ v for k, v in totals.items()}
        rates = {
            "retorno_unitario_por_aposta": ("unidades", "apostas"),
            "retorno_unitario_por_ciclo_observado": ("unidades", "ciclos"),
            "taxa_acerto": ("wins", "apostas"),
            "retorno_sobre_capital_apostado": ("lucro", "capital"),
        }
        estimated = {k: number(ratio(sums[a], sums[b])) for k, (a, b) in rates.items()}
        replicates = {k: ratio(samples[a], samples[b]) for k, (a, b) in rates.items()}
        point_dd, dd_samples = drawdown(unit, days)
        estimated["drawdown_unidades"] = point_dd if eligible.any() else None
        replicates["drawdown_unidades"] = dd_samples
        enough = np.count_nonzero(totals["ciclos"]) >= 2
        intervals = {k: interval(v, enough_days=enough) for k, v in replicates.items()}
        result = {
            "ciclos_observados": int(sums["ciclos"]),
            "apostas": int(sums["apostas"]),
            "wins": int(sums["wins"]),
            "losses": int(sums["apostas"] - sums["wins"]),
            "pnl_unidades": float(sums["unidades"]) if eligible.any() else None,
            "pnl_nas_stakes_de_origem": float(sums["lucro"]) if eligible.any() else None,
            "total_apostado_origem": float(sums["capital"]) if eligible.any() else None,
            **estimated,
            "ic95": intervals,
        }
        return result, replicates

    def calibration(self, days: DaySamples, mask: np.ndarray) -> dict:
        """Mede frequência empírica, escore médio e Brier por faixa pré-fixada."""
        out = {}
        for low, high in BINS:
            limit = self.score <= high if high == 1 else self.score < high
            bucket = self.observed & mask & (self.score >= low) & limit
            hits = self.win[bucket]
            scores = self.score[bucket]
            n = days.daily(bucket)
            wr = ratio(days.counts @ days.daily(bucket & self.win), days.counts @ n)
            label = f"[{low},{high}{']' if high == 1 else ')'}"
            out[label] = {
                "n": len(scores),
                "wins": int(hits.sum()),
                "escore_medio": float(scores.mean()) if len(scores) else None,
                "taxa_acerto": float(hits.mean()) if len(hits) else None,
                "taxa_acerto_ic95": interval(wr, enough_days=np.count_nonzero(n) >= 2),
                "brier": float(np.square(scores - hits).mean()) if len(scores) else None,
            }
        return out


def paired(left: Trades, right: Trades, days: DaySamples) -> dict:
    """Estima diferenças direita menos esquerda somente na interseção observável."""
    shared = left.observed & right.observed
    one, boot_one = left.evaluate(days, shared)
    two, boot_two = right.evaluate(days, shared)
    enough = len(np.unique(days.day[shared])) >= 2
    return {
        "ciclos_comuns": int(shared.sum()),
        "apostas_esquerda": one["apostas"],
        "apostas_direita": two["apostas"],
        "diferencas": {
            k: {
                "estimativa": two[k] - one[k] if one[k] is not None and two[k] is not None else None,
                "ic95": interval(boot_two[k] - v, enough_days=enough),
            }
            for k, v in boot_one.items()
        },
    }
