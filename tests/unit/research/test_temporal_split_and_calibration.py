"""Testes de split temporal com purga, calibracao multiclasse e baselines estendidos."""

from __future__ import annotations

import numpy as np
import pytest

from src.research.calibration.multiclass_calibrator import (
    TemperatureCalibrator,
    build_calibrated_probabilities,
    conservative_prob_lower,
    summarize_calibration,
)
from src.research.training.baselines import (
    apply_virtual_gate_actions,
    evaluate_policy_actions,
    per_cycle_returns,
    raw_laya_actions,
)
from src.research.training.temporal_split import split_temporal_purged


def test_split_temporal_purged_enforces_order_and_purge() -> None:
    """Garante ordem estrita treino -> purga -> calibracao -> purga -> confirmacao sem sobreposicao."""
    epochs = [1_700_000_000 + i * 60 for i in range(40)]
    split = split_temporal_purged(epochs, train_ratio=0.5, cal_ratio=0.25, purge_bars=2)
    assert split.train_idx[-1] + 2 < split.cal_idx[0]
    assert split.cal_idx[-1] + 2 < split.confirm_idx[0]
    assert set(split.train_idx).isdisjoint(split.cal_idx)
    assert set(split.cal_idx).isdisjoint(split.confirm_idx)
    assert split.train_window[1] < split.cal_window[0]
    assert split.cal_window[1] < split.confirm_window[0]

    with pytest.raises(ValueError, match="10"):
        split_temporal_purged(epochs[:5])
    with pytest.raises(ValueError, match="crescentes"):
        split_temporal_purged([100, 100, *epochs[2:12]])
    with pytest.raises(ValueError, match="purge_bars"):
        split_temporal_purged(epochs, purge_bars=-1)
    with pytest.raises(ValueError, match="Proporcoes"):
        split_temporal_purged(epochs, train_ratio=0.8, cal_ratio=0.2)
    with pytest.raises(ValueError, match="suficientes"):
        split_temporal_purged(epochs[:12], train_ratio=0.5, cal_ratio=0.25, purge_bars=5)


def test_temperature_calibrator_and_conservative_lower_bound() -> None:
    """Valida ajuste scipy, Brier/log-loss/faixas e separacao de Wilson do suporte minimo."""
    rng = np.random.default_rng(42)
    logits = rng.normal(size=(60, 3))
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    raw_probs = exp / exp.sum(axis=1, keepdims=True)
    y_true = np.argmax(raw_probs, axis=1)

    cal = TemperatureCalibrator().fit(raw_probs, y_true)
    transformed = cal.transform(raw_probs)
    assert transformed.shape == (60, 3)
    assert np.allclose(transformed.sum(axis=1), 1.0, atol=1e-6)

    summary = summarize_calibration(cal, raw_probs, y_true)
    assert summary.brier_after >= 0.0
    assert summary.log_loss_after >= 0.0
    assert 0.0 <= summary.ece <= 1.0
    assert len(summary.bins) >= 1

    assert conservative_prob_lower(0.65, 10, min_support=30) == 0.0
    low = conservative_prob_lower(0.65, 100, min_support=30)
    assert 0.0 < low < 0.65

    objs = build_calibrated_probabilities(transformed[:3], artifact_version="art-1", support=100, min_support=30)
    assert len(objs) == 3 and objs[0].artifact_version == "art-1"

    with pytest.raises(ValueError, match="temperature"):
        TemperatureCalibrator(temperature=0.0)
    with pytest.raises(ValueError, match="shape"):
        cal.fit([[0.5, 0.5]], [0])
    with pytest.raises(ValueError, match="shape"):
        cal.transform([[0.5, 0.5]])
    with pytest.raises(ValueError, match="p_cal"):
        conservative_prob_lower(1.5, 100)


def test_extended_baselines_and_virtual_gates() -> None:
    """Valida laya_raw, per_cycle_returns, max_loss_streak, abstentions e gates 0/1/2/3."""
    actions = raw_laya_actions([0.6, 0.4, 0.5], [0.4, 0.6, 0.5])
    assert actions == ["CALL", "PUT", "ABSTAIN"]
    labels = ["CALL", "CALL", "EMPATE"]
    payouts = [0.78, 0.78, 0.78]
    ev = evaluate_policy_actions("laya_raw", actions, labels, payouts)  # type: ignore[arg-type]
    assert ev.max_loss_streak == 1 and ev.abstentions == 1
    assert per_cycle_returns(actions, labels, payouts) == [0.78, -1.0, 0.0]  # type: ignore[arg-type]

    ev_asym = evaluate_policy_actions(
        "asym",
        ["CALL", "PUT"],
        ["CALL", "PUT"],
        [0.78, 0.78],
        payout_put_rates=[0.60, 0.60],
    )
    assert ev_asym.pnl_units == pytest.approx(1.38)
    assert per_cycle_returns(["CALL", "PUT"], ["CALL", "PUT"], [0.78, 0.78], payout_put_rates=[0.60, 0.60]) == [
        0.78,
        0.60,
    ]
    with pytest.raises(ValueError, match="payout_put_rates"):
        evaluate_policy_actions("asym", ["CALL"], ["CALL"], [0.78], payout_put_rates=[0.60, 0.60])
    with pytest.raises(ValueError, match="payout_put_rates"):
        per_cycle_returns(["CALL"], ["CALL"], [0.78], payout_put_rates=[0.60, 0.60])

    gated0 = apply_virtual_gate_actions(["CALL", "PUT", "CALL"], ["PUT", "CALL", "CALL"], threshold=0)  # type: ignore[arg-type]
    assert gated0 == ["CALL", "PUT", "CALL"]
    gated1 = apply_virtual_gate_actions(
        ["CALL", "ABSTAIN", "PUT", "CALL"],
        ["PUT", "CALL", "CALL", "CALL"],
        threshold=1,  # type: ignore[arg-type]
    )
    assert gated1 == ["ABSTAIN", "ABSTAIN", "PUT", "CALL"]

    with pytest.raises(ValueError, match="tamanho"):
        raw_laya_actions([0.5], [0.5, 0.5])
    with pytest.raises(ValueError, match="tamanho"):
        per_cycle_returns(["CALL"], ["CALL", "PUT"], [0.78])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tamanho"):
        apply_virtual_gate_actions(["CALL"], ["CALL", "PUT"], threshold=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="threshold"):
        apply_virtual_gate_actions(["CALL"], ["CALL"], threshold=-1)  # type: ignore[arg-type]
