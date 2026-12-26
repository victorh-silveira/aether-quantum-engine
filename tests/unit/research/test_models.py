"""Testes unitarios das metricas probabilisticas e adaptadores ML opcionais."""

import sys
from types import SimpleNamespace

import pytest

from src.research.training.models import (
    build_candidate_estimator,
    multiclass_brier_score,
    multiclass_log_loss,
)


def test_brier_and_log_loss():
    """Valida Brier score, log-loss e erros de dimensao."""
    probs = [[0.8, 0.1, 0.1], [0.1, 0.7, 0.2]]
    y_true = [0, 1]
    assert multiclass_brier_score(probs, y_true) == pytest.approx(0.1)
    assert multiclass_log_loss(probs, y_true) > 0.0

    with pytest.raises(ValueError, match="Dimensoes"):
        multiclass_brier_score([], [])
    with pytest.raises(ValueError, match="Dimensoes"):
        multiclass_log_loss([[1.0, 0.0, 0.0]], [])


def test_build_candidate_estimator_with_stub_and_missing(monkeypatch):
    """Cobre ausencia de scikit-learn e criacao dos tres estimadores candidatos."""
    import importlib

    real_import_module = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name: (
            (_ for _ in ()).throw(ImportError("no sklearn")) if name.startswith("sklearn") else real_import_module(name)
        ),
    )
    with pytest.raises(RuntimeError, match="scikit-learn"):
        build_candidate_estimator("logistic")

    monkeypatch.setattr(importlib, "import_module", real_import_module)
    monkeypatch.setitem(
        sys.modules, "sklearn.linear_model", SimpleNamespace(LogisticRegression=lambda **kw: ("lr", kw))
    )
    monkeypatch.setitem(sys.modules, "sklearn.naive_bayes", SimpleNamespace(GaussianNB=lambda: ("nb", {})))
    monkeypatch.setitem(
        sys.modules, "sklearn.ensemble", SimpleNamespace(HistGradientBoostingClassifier=lambda **kw: ("gbm", kw))
    )
    assert build_candidate_estimator("logistic", seed=7)[0] == "lr"
    assert build_candidate_estimator("naive_bayes")[0] == "nb"
    assert build_candidate_estimator("gbm", seed=7)[0] == "gbm"
    with pytest.raises(ValueError, match="desconhecido"):
        build_candidate_estimator("unknown")
