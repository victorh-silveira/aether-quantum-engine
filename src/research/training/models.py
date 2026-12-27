"""Metricas probabilisticas e adaptadores de modelos candidatos (Fase 4)."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from src.domain.features.feature_vector import (
    CANONICAL_FEATURE_ORDER,
    FEATURE_FAMILIES,
    FEATURE_VERSION,
    FeatureSchemaError,
    FeatureVector,
)


def extract_feature_matrix(
    vectors: Sequence[FeatureVector],
    *,
    families: Sequence[str] | None = None,
    expected_version: str = FEATURE_VERSION,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Extrai matriz float64 na ordem canonica ou por familias selecionadas."""
    if families is None:
        columns = CANONICAL_FEATURE_ORDER
    else:
        ordered: list[str] = []
        for family in families:
            if family not in FEATURE_FAMILIES:
                raise ValueError(f"Familia de features desconhecida: {family}")
            ordered.extend(FEATURE_FAMILIES[family])
        columns = tuple(ordered)
    if not vectors:
        return np.empty((0, len(columns)), dtype=np.float64), columns
    rows: list[list[float]] = []
    for fv in vectors:
        if fv.feature_version != expected_version:
            raise FeatureSchemaError(f"feature_version incompativel: {fv.feature_version!r}")
        rows.append([float(getattr(fv, col)) for col in columns])
    return np.asarray(rows, dtype=np.float64), columns


def multiclass_brier_score(probs: Sequence[Sequence[float]], y_true: Sequence[int]) -> float:
    """Calcula Brier score multiclasse medio (classes 0=CALL, 1=PUT, 2=EMPATE)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[0] != y.shape[0]:
        raise ValueError("Dimensoes invalidas para probs e y_true")
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def multiclass_log_loss(probs: Sequence[Sequence[float]], y_true: Sequence[int], *, eps: float = 1e-12) -> float:
    """Calcula log-loss multiclasse com clipping numerico seguro."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(y_true, dtype=np.int64)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[0] != y.shape[0]:
        raise ValueError("Dimensoes invalidas para probs e y_true")
    chosen = p[np.arange(len(y)), y]
    return float(-np.mean(np.log(chosen)))


def build_candidate_estimator(name: str, *, seed: int = 1729) -> Any:
    """Instancia estimador candidato tabular via dependencia opcional scikit-learn."""
    try:
        linear_model = importlib.import_module("sklearn.linear_model")
        naive_bayes = importlib.import_module("sklearn.naive_bayes")
        ensemble = importlib.import_module("sklearn.ensemble")
    except ImportError as exc:
        raise RuntimeError("Dependencia opcional 'scikit-learn' nao instalada (extra research)") from exc
    if name == "logistic":
        return linear_model.LogisticRegression(max_iter=1000, random_state=seed)
    if name == "naive_bayes":
        return naive_bayes.GaussianNB()
    if name == "gbm":
        return ensemble.HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(f"Estimador candidato desconhecido: {name}")
