"""Calibracao multiclasse por temperatura e limite inferior conservador (Fase 4)."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np

from src.domain.decision.ev_policy import CalibratedProbabilities, wilson_lower_bound
from src.research.training.models import multiclass_brier_score, multiclass_log_loss


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """Faixa de confiabilidade comparando probabilidade prevista e taxa empirica."""

    bin_low: float
    bin_high: float
    count: int
    mean_pred: float
    empirical_rate: float


@dataclass(frozen=True, slots=True)
class CalibrationSummary:
    """Metricas de calibracao antes e depois do ajuste por temperatura."""

    temperature: float
    brier_before: float
    brier_after: float
    log_loss_before: float
    log_loss_after: float
    bins: tuple[CalibrationBin, ...]
    ece: float = 0.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Calcula softmax numericamente estavel linha a linha."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


class TemperatureCalibrator:
    """Calibrador por temperatura em 3 classes (0=CALL, 1=PUT, 2=EMPATE)."""

    def __init__(self, temperature: float = 1.0) -> None:
        """Inicializa o calibrador com temperatura positiva."""
        if not (isfinite(temperature) and temperature > 0.0):
            raise ValueError("temperature deve ser positiva e finita")
        self.temperature = float(temperature)

    def fit(self, probs: Sequence[Sequence[float]], y_true: Sequence[int]) -> TemperatureCalibrator:
        """Ajusta temperatura minima de log-loss via scipy.optimize.minimize."""
        from scipy.optimize import minimize  # noqa: PLC0415

        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
        y = np.asarray(y_true, dtype=np.int64)
        if p.ndim != 2 or p.shape[1] != 3 or len(y) != p.shape[0] or len(y) == 0:
            raise ValueError("probs deve ter shape (N, 3) e y_true tamanho N > 0")
        log_p = np.log(p)

        def _nll(params: np.ndarray) -> float:
            """Calcula log-loss negativo para temperatura candidata."""
            temp = float(params[0])
            calibrated = _softmax(log_p / temp)
            return multiclass_log_loss(calibrated, y)

        minimize = importlib.import_module("scipy.optimize").minimize
        res = minimize(_nll, x0=np.array([1.0]), bounds=[(0.1, 10.0)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        return self

    def transform(self, probs: Sequence[Sequence[float]]) -> np.ndarray:
        """Aplica a temperatura ajustada preservando soma unitaria em 3 classes."""
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError("probs deve ter shape (N, 3)")
        return _softmax(np.log(p) / self.temperature)


def compute_reliability_bins(
    probs: Sequence[Sequence[float]],
    y_true: Sequence[int],
    *,
    n_bins: int = 5,
) -> tuple[CalibrationBin, ...]:
    """Agrupa previsoes da classe vencedora em faixas de confianca."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    pred_cls = np.argmax(p, axis=1)
    pred_prob = p[np.arange(len(y)), pred_cls]
    correct = (pred_cls == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []
    for idx in range(n_bins):
        low, high = float(edges[idx]), float(edges[idx + 1])
        mask = (pred_prob >= low) & (pred_prob <= high if idx == n_bins - 1 else pred_prob < high)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        bins.append(
            CalibrationBin(
                bin_low=low,
                bin_high=high,
                count=cnt,
                mean_pred=float(np.mean(pred_prob[mask])),
                empirical_rate=float(np.mean(correct[mask])),
            )
        )
    return tuple(bins)


def summarize_calibration(
    calibrator: TemperatureCalibrator,
    raw_probs: Sequence[Sequence[float]],
    y_true: Sequence[int],
) -> CalibrationSummary:
    """Resume Brier, log-loss, ECE e faixas antes e depois da calibracao."""
    cal_probs = calibrator.transform(raw_probs)
    bins = compute_reliability_bins(cal_probs, y_true)
    total = sum(b.count for b in bins)
    ece = sum((b.count / total) * abs(b.mean_pred - b.empirical_rate) for b in bins) if total > 0 else 0.0
    return CalibrationSummary(
        temperature=calibrator.temperature,
        brier_before=multiclass_brier_score(raw_probs, y_true),
        brier_after=multiclass_brier_score(cal_probs, y_true),
        log_loss_before=multiclass_log_loss(raw_probs, y_true),
        log_loss_after=multiclass_log_loss(cal_probs, y_true),
        bins=bins,
        ece=ece,
    )


def conservative_prob_lower(
    p_cal: float,
    support: int,
    *,
    z: float = 1.96,
    min_support: int = 30,
) -> float:
    """Aplica piso amostral de Wilson sobre probabilidade calibrada, exigindo suporte minimo."""
    if not (isfinite(p_cal) and 0.0 <= p_cal <= 1.0):
        raise ValueError("p_cal deve estar em [0.0, 1.0]")
    if support < min_support or support <= 0:
        return 0.0
    wins = int(round(p_cal * support))
    return min(float(p_cal), wilson_lower_bound(wins, support, z=z))


def build_calibrated_probabilities(
    cal_probs: np.ndarray,
    *,
    artifact_version: str,
    support: int,
    min_support: int = 30,
) -> list[CalibratedProbabilities]:
    """Converte matriz (N, 3) calibrada em objetos CalibratedProbabilities validados."""
    out: list[CalibratedProbabilities] = []
    for row in cal_probs:
        p_call, p_put, p_tie = float(row[0]), float(row[1]), float(row[2])
        total = p_call + p_put + p_tie
        p_call /= total
        p_put /= total
        p_tie /= total
        out.append(
            CalibratedProbabilities(
                p_call=p_call,
                p_put=p_put,
                p_tie=p_tie,
                p_call_lower=conservative_prob_lower(p_call, support, min_support=min_support),
                p_put_lower=conservative_prob_lower(p_put, support, min_support=min_support),
                artifact_version=artifact_version,
            )
        )
    return out
