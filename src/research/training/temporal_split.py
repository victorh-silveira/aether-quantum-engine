"""Separacao temporal estrita treino -> purga -> calibracao -> purga -> confirmacao."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    """Indices e janelas UTC sem vazamento temporal nem sobreposicao."""

    train_idx: np.ndarray
    cal_idx: np.ndarray
    confirm_idx: np.ndarray
    purge_bars: int
    train_window: tuple[int, int]
    cal_window: tuple[int, int]
    confirm_window: tuple[int, int]


def split_temporal_purged(
    epochs: Sequence[int],
    *,
    train_ratio: float = 0.5,
    cal_ratio: float = 0.25,
    purge_bars: int = 1,
) -> TemporalSplit:
    """Divide serie ordenada em treino, calibracao e confirmacao com purga entre blocos."""
    arr = np.asarray(epochs, dtype=np.int64)
    n = len(arr)
    if n < 10:
        raise ValueError("Serie precisa de pelo menos 10 observacoes para split com purga")
    if np.any(np.diff(arr) <= 0):
        raise ValueError("epochs devem estar estritamente crescentes")
    if purge_bars < 0:
        raise ValueError("purge_bars nao pode ser negativo")
    if not (0.1 <= train_ratio < 0.9 and 0.1 <= cal_ratio < 0.9 and train_ratio + cal_ratio < 0.95):
        raise ValueError("Proporcoes invalidas para treino e calibracao")
    train_end = max(1, int(n * train_ratio))
    cal_start = train_end + purge_bars
    cal_size = max(1, int(n * cal_ratio))
    cal_end = cal_start + cal_size
    confirm_start = cal_end + purge_bars
    if confirm_start >= n:
        raise ValueError("Purga e proporcoes nao deixam amostras suficientes para confirmacao")
    train_idx = np.arange(0, train_end, dtype=np.int64)
    cal_idx = np.arange(cal_start, cal_end, dtype=np.int64)
    confirm_idx = np.arange(confirm_start, n, dtype=np.int64)
    return TemporalSplit(
        train_idx=train_idx,
        cal_idx=cal_idx,
        confirm_idx=confirm_idx,
        purge_bars=purge_bars,
        train_window=(int(arr[train_idx[0]]), int(arr[train_idx[-1]])),
        cal_window=(int(arr[cal_idx[0]]), int(arr[cal_idx[-1]])),
        confirm_window=(int(arr[confirm_idx[0]]), int(arr[confirm_idx[-1]])),
    )
