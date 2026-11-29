"""Testes unitarios da Fase 2 e Fase 3: val_train, LoRA/Soup, calibracao, Optuna, Monte Carlo e drift."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pytest
import torch
from torch import nn

from src.domain.indicators.technical_indicators import IndicatorSnapshot
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.telemetry.otel_business_instrumentor import BusinessMetricsInstrumentor
from tools.laya_workflow import calibration, dataset, hpo_optuna, lora_adapter, risk_monte_carlo


def _fake_bars(n: int = 420) -> list[Candle]:
    return [
        Candle(
            "R_10",
            100.0,
            102.0,
            98.0,
            101.0 if i % 2 == 0 else 99.0,
            datetime.fromtimestamp(1_764_000_000 + i * 300, tz=UTC),
            1_764_000_000 + i * 300,
        )
        for i in range(n)
    ]


def test_build_splits_separates_val_train_from_calibration():
    bars = _fake_bars(420)
    splits, stats = dataset.build_splits(bars, {}, bars[120].epoch, bars[-1].epoch + 300)
    assert list(splits.keys()) == ["train", "val_train", "calibration", "selection", "test"]
    assert all(len(v) > 0 for v in splits.values())
    assert len(stats["edges"]) == 6


def test_lora_inject_merge_exact_and_model_soup_deltas():
    class _ToyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8)
            self.v_proj = nn.Linear(8, 8)

        def forward(self, x):
            return self.v_proj(self.q_proj(x))

    torch.manual_seed(0)
    model = _ToyEncoder()
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    injected = lora_adapter.inject_lora(model, rank=2, alpha=4.0, dropout=0.0, target_substrings=("q_proj", "v_proj"))
    assert injected == 2
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, lora_adapter.LoRALinear):
                m.lora_b.fill_(0.05)
    model.eval()
    x = torch.randn(3, 8)
    before = model(x).detach()
    merged_count = lora_adapter.merge_and_unload(model)
    assert merged_count == 2
    after = model(x).detach()
    assert torch.allclose(before, after, atol=1e-5)

    st1 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    st2 = {k: v.detach().clone() + 0.02 for k, v in base_state.items()}
    soup = lora_adapter.build_model_soup(base_state, [st1, st2])
    expected_q = base_state["q_proj.weight"] + 0.5 * (
        (st1["q_proj.weight"] - base_state["q_proj.weight"]) + (st2["q_proj.weight"] - base_state["q_proj.weight"])
    )
    assert torch.allclose(soup["q_proj.weight"], expected_q, atol=1e-5)


def test_calibrators_and_conformal_tau():
    rng = np.random.default_rng(17)
    logits = rng.normal(0.0, 1.5, size=200)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(200) < probs).astype(np.int64)
    res = calibration.select_best_calibrator(probs, y, n_splits=4)
    assert res["selected"] in {"temperature", "platt", "beta"}
    cal_probs = res["calibrator"].predict(probs)
    assert cal_probs.shape == probs.shape
    tau = calibration.select_conformal_tau(probs, y, payout_rate=0.75, margin=0.01, min_coverage=0.10)
    assert 0.50 <= tau <= 0.74


def test_optuna_hpo_and_risk_monte_carlo():
    snap = IndicatorSnapshot(
        close=4900.0,
        ema_9=4900.0,
        ema_20=4900.0,
        ema_21=4900.0,
        ema_50=4899.0,
        ema_spread_atr=0.5,
        ema20_slope=0.1,
        ema50_slope=0.1,
        rsi_7=55.0,
        rsi_14=55.0,
        macd=0.5,
        macd_signal=0.3,
        macd_hist=0.2,
        macd_hist_delta=0.1,
        adx_14=20.0,
        plus_di_14=22.0,
        minus_di_14=18.0,
        di_diff_14=4.0,
        adx_20=20.0,
        di_diff_20=4.0,
        cci_14=20.0,
        cmo_14=10.0,
        stoch_k=60.0,
        stoch_d=55.0,
        williams_r_14=-40.0,
        roc_14=0.05,
        bollinger_pct_b=0.5,
        bollinger_width=0.01,
        keltner_pct_b=0.5,
        atr_14=2.0,
        atr_50=2.0,
        atr_ratio=1.0,
        hurst_14=0.6,
        body_atr=0.5,
        upper_wick_atr=0.1,
        lower_wick_atr=0.1,
        candle_dir=1.0,
        streak=1.0,
        session_zscore=0.2,
    )
    snaps = [snap] * 80
    decs = [LayaDecision("R_10", TradeDirection.CALL, 0.58, 0.58, 0.42, 0.58, 10.0, {}) for _ in range(80)]
    y_true = [1 if i % 2 == 0 else 0 for i in range(80)]
    hpo = hpo_optuna.optimize_skip_policy(snaps, decs, y_true, n_trials=3)
    assert hpo["n_trials"] == 3 and "min_body_atr" in hpo["best_params"]

    mc = risk_monte_carlo.simulate_risk_strategies(win_probs=(0.50,), n_paths=30, n_trades=20, seed=17)
    assert "p=0.50" in mc["scenarios"]
    assert "kelly_selective" in mc["scenarios"]["p=0.50"]


def test_business_instrumentor_drift_metrics_and_prometheus_lines():
    inst = BusinessMetricsInstrumentor("test_drift")
    assert inst.compute_rolling_ece() is None
    assert inst.compute_win_rate_zscore() is None
    assert inst.compute_predicted_call_fraction() is None
    assert inst.is_calibration_drift_alert() is False

    for i in range(55):
        inst.record_trade(
            symbol="R_10",
            direction="CALL",
            won=(i % 5 == 0),
            profit=7.5 if i % 5 == 0 else -10.0,
            predicted_prob=0.80,
            stake=10.0,
        )
    assert len(inst._recent_outcomes) == 50
    assert inst.compute_rolling_ece() is not None
    assert inst.compute_win_rate_zscore() < -2.5
    assert inst.compute_predicted_call_fraction() == pytest.approx(1.0)
    assert inst.is_calibration_drift_alert() is True
    prom = inst.format_prometheus_metrics()
    assert "aether_trading_ece_score" in prom
    assert "aether_trading_wr_zscore" in prom
    assert "aether_trading_predicted_call_fraction" in prom
    assert "aether_trading_drift_alert 1" in prom
