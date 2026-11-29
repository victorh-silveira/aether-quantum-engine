"""Calibracao pos-treino comparativa (Temperature, Platt, Beta) e abstencao conformal."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from tools.laya_workflow.evaluation import _compute_ece


def _logit(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def _log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1.0 - p)))


class TemperatureCalibrator:
    """Escala temperatura unica T > 0 sobre logits preservando ordenacao."""

    def __init__(self) -> None:
        self.temperature: float = 1.0

    def fit(self, probs: np.ndarray, y: np.ndarray) -> TemperatureCalibrator:
        """Ajusta temperatura minimizando NLL via L-BFGS-B."""
        logits = _logit(probs)
        res = minimize(
            lambda t: _log_loss(_sigmoid(logits / max(0.05, float(t[0]))), y),
            x0=np.array([1.0]),
            bounds=[(0.1, 10.0)],
            method="L-BFGS-B",
        )
        self.temperature = float(res.x[0])
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        """Aplica temperatura ajustada aos logits."""
        return _sigmoid(_logit(probs) / self.temperature)


class PlattCalibrator:
    """Regressao logistica sobre logits para corrigir vies de intercepto e escala."""

    def __init__(self) -> None:
        self._clf = LogisticRegression(C=10.0, max_iter=500)

    def fit(self, probs: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        """Ajusta a*logit + b sobre dados reservados de calibracao."""
        self._clf.fit(_logit(probs).reshape(-1, 1), y)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        """Retorna probabilidades calibradas."""
        return self._clf.predict_proba(_logit(probs).reshape(-1, 1))[:, 1]


class BetaCalibrator:
    """Beta Calibration: a*log(p) - b*log(1-p) + c para corrigir assimetria nas caudas."""

    def __init__(self) -> None:
        self._clf = LogisticRegression(C=10.0, max_iter=500)

    def _features(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.column_stack([np.log(p), -np.log(1.0 - p)])

    def fit(self, probs: np.ndarray, y: np.ndarray) -> BetaCalibrator:
        """Ajusta parametros Beta via verossimilhanca logistica."""
        self._clf.fit(self._features(probs), y)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        """Retorna probabilidades calibradas nas caudas."""
        return self._clf.predict_proba(self._features(probs))[:, 1]


def select_best_calibrator(probs: np.ndarray, y_true: np.ndarray, *, n_splits: int = 5) -> dict:
    """Compara Temperature, Platt e Beta em CV interno OOF dentro de calibration.jsonl."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    skf = StratifiedKFold(n_splits=max(2, min(n_splits, int(np.bincount(y).min()))), shuffle=False)
    builders = {
        "temperature": TemperatureCalibrator,
        "platt": PlattCalibrator,
        "beta": BetaCalibrator,
    }
    report: dict[str, dict] = {}
    best_name, best_loss = "temperature", math.inf
    for name, cls in builders.items():
        oof = np.zeros_like(p)
        for tr_idx, va_idx in skf.split(p, y):
            cal = cls().fit(p[tr_idx], y[tr_idx])
            oof[va_idx] = cal.predict(p[va_idx])
        confs = np.maximum(oof, 1.0 - oof).tolist()
        hits = ((oof >= 0.5).astype(np.int64) == y).astype(np.int64).tolist()
        nll = _log_loss(oof, y)
        ece = float(_compute_ece(confs, hits))
        report[name] = {"log_loss": nll, "ece": ece}
        if nll < best_loss:
            best_loss, best_name = nll, name
    fitted = builders[best_name]().fit(p, y)
    return {"selected": best_name, "calibrator": fitted, "cv": report}


def select_conformal_tau(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    payout_rate: float = 0.75,
    margin: float = 0.015,
    min_coverage: float = 0.10,
    z: float = 1.645,
) -> float:
    """Seleciona tau onde o limite inferior de Wilson supera breakeven + margem."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    confs = np.maximum(p, 1.0 - p)
    hits = ((p >= 0.5).astype(np.int64) == y).astype(np.float64)
    target = 1.0 / (1.0 + payout_rate) + margin
    best_tau = 0.50
    for step in range(50, 76, 2):
        tau = step / 100.0
        mask = confs >= tau
        n_sel = int(np.sum(mask))
        if n_sel == 0 or (n_sel / len(y)) < min_coverage:
            continue
        phat = float(np.mean(hits[mask]))
        denom = 1.0 + (z * z) / n_sel
        center = phat + (z * z) / (2.0 * n_sel)
        rad = z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n_sel)) / n_sel)
        wilson_low = (center - rad) / denom
        if wilson_low >= target:
            return tau
    return best_tau
