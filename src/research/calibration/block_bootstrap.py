"""Bootstrap pareado por blocos de dias UTC para inferencia estatistica causal."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class BootstrapCI:
    """Resumo de intervalo de confianca obtido por bootstrap em blocos diarios."""

    mean_diff: float
    ci_low: float
    ci_high: float
    blocks: int
    replicas: int
    alpha: float


def paired_day_block_bootstrap(
    day_ids: Sequence[str],
    candidate_returns: Sequence[float],
    baseline_returns: Sequence[float],
    *,
    replicas: int = 2000,
    alpha: float = 0.05,
    seed: int = 1729,
) -> BootstrapCI:
    """Calcula IC bilateral para a diferenca media pareada reamostrando dias UTC."""
    n = len(day_ids)
    if len(candidate_returns) != n or len(baseline_returns) != n:
        raise ValueError("day_ids, candidate_returns e baseline_returns devem ter o mesmo tamanho")
    if n == 0:
        raise ValueError("series nao podem estar vazias")
    if replicas < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("replicas >= 1 e 0 < alpha < 1 sao obrigatorios")
    diffs_by_day: dict[str, list[float]] = {}
    for day, cand, base in zip(day_ids, candidate_returns, baseline_returns, strict=True):
        diffs_by_day.setdefault(day, []).append(float(cand) - float(base))
    block_keys = sorted(diffs_by_day)
    block_sums = np.array([sum(diffs_by_day[k]) for k in block_keys], dtype=np.float64)
    block_counts = np.array([len(diffs_by_day[k]) for k in block_keys], dtype=np.float64)
    n_blocks = len(block_keys)
    observed = float(block_sums.sum() / block_counts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(replicas, n_blocks))
    boot_means = block_sums[idx].sum(axis=1) / block_counts[idx].sum(axis=1)
    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(boot_means, [low_q, high_q])
    return BootstrapCI(
        mean_diff=observed,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        blocks=n_blocks,
        replicas=replicas,
        alpha=alpha,
    )
