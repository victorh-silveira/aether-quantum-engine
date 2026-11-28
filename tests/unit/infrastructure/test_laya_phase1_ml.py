"""Testes unitarios da Fase 1 ML: simetria, gate EV/ECE/binomial, bf16 e benchmark."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl
import pytest
import torch

from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.inference.laya_decision_adapter import (
    average_symmetric_probs,
    reverse_direction_questions,
)
from tools.laya_workflow import evaluation, fast_backend, tabular_baseline


def test_reverse_direction_questions_and_symmetric_average():
    q = {
        "direction": {
            "type": "choice",
            "instructions": "dir",
            "criteria": {"CALL": "up", "PUT": "down"},
        },
        "meta": "keep",
    }
    rev = reverse_direction_questions(q)
    assert list(rev["direction"]["criteria"].keys()) == ["PUT", "CALL"] and rev["meta"] == "keep"
    raw_cp = {"answers": {"direction": {"probabilities": {"CALL": 0.70, "PUT": 0.30}}}}
    raw_pc = {"answers": {"direction": {"probabilities": {"CALL": 0.50, "PUT": 0.50}}}}
    direction, pc, pp, conf = average_symmetric_probs(raw_cp, raw_pc, {"ema_20": 10.0, "ema_50": 9.0})
    assert direction is TradeDirection.CALL
    assert pc == pytest.approx(0.60) and pp == pytest.approx(0.40) and conf == pytest.approx(0.60)


def test_promotion_allowed_rejects_negative_ev_and_accepts_calibrated_positive_ev():
    base = {
        "n": 1000,
        "recall": {"CALL": 0.50, "PUT": 0.50},
        "predicted_call_fraction": 0.50,
        "brier": 0.25,
        "log_loss": 0.693,
        "ece": 0.03,
        "selective_coverage": 0.20,
        "selective_ev": -0.05,
        "binomial_p_value": 0.90,
    }
    neg_ev = {**base, "log_loss": 0.68, "ece": 0.01, "brier": 0.24}
    assert evaluation.promotion_allowed(neg_ev, base) is False

    good = {
        **base,
        "brier": 0.23,
        "log_loss": 0.66,
        "ece": 0.01,
        "selective_coverage": 0.25,
        "selective_ev": 0.05,
        "binomial_p_value": 0.01,
    }
    assert evaluation.promotion_allowed(good, base) is True


def test_resolve_amp_dtype_prefers_bf16_when_supported(monkeypatch: pytest.MonkeyPatch):
    cuda_dev = torch.device("cuda", 0)
    cpu_dev = torch.device("cpu")
    assert fast_backend.resolve_amp_dtype(cpu_dev, amp=True) is None
    assert fast_backend.resolve_amp_dtype(cuda_dev, amp=False) is None
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert fast_backend.resolve_amp_dtype(cuda_dev, amp=True) is torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert fast_backend.resolve_amp_dtype(cuda_dev, amp=True) is torch.float16


def test_tabular_walk_forward_benchmark_runs_on_synthetic_parquet(tmp_path):
    bars = [
        Candle(
            "R_10",
            4900.0 + (i % 7) * 0.5,
            4902.0 + (i % 7) * 0.5,
            4898.0 + (i % 7) * 0.5,
            4900.0 + ((i + 1) % 7) * 0.5 + (0.2 if i % 2 == 0 else -0.2),
            datetime.fromtimestamp(1_764_000_000 + i * 300, tz=UTC),
            1_764_000_000 + i * 300,
        )
        for i in range(900)
    ]
    pl.DataFrame(
        [
            {"symbol": b.symbol, "open": b.open, "high": b.high, "low": b.low, "close": b.close, "epoch": b.epoch}
            for b in bars
        ]
    ).write_parquet(tmp_path / "candles.parquet")
    report = tabular_baseline.run_walk_forward_benchmark(tmp_path, n_folds=3, embargo=6)
    assert report["kill_switch"] in {"GO", "NO-GO"}
    assert "logreg_l2" in report["models"] and "hist_gbdt" in report["models"]
    assert report["models"]["logreg_l2"]["oof"]["n"] > 0
