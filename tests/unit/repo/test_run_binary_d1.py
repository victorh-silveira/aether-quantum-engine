"""Testes unitarios para dimensionamento e defaults de tools/run_binary_d1.py."""

from __future__ import annotations

import inspect

import pytest

from tools.run_binary_d1 import (
    KELLY_QUARTER_PCT,
    MAX_STAKE_PCT,
    _compute_binary_stake,
    run_binary_d1,
)


def test_compute_binary_stake_paroli_progression_and_cap() -> None:
    """Valida progressao Paroli 2.5%->5.0% e respeito ao teto de 5%."""
    stake0, mult0 = _compute_binary_stake(100.0, 0.025, win_streak=0, sizing_mode="paroli")
    stake1, mult1 = _compute_binary_stake(100.0, 0.025, win_streak=1, sizing_mode="paroli")
    stake2, mult2 = _compute_binary_stake(100.0, 0.025, win_streak=2, sizing_mode="paroli")
    stake4, mult4 = _compute_binary_stake(100.0, 0.025, win_streak=4, sizing_mode="paroli")

    assert (stake0, mult0) == (2.5, 1.0)
    assert (stake1, mult1) == (3.75, 1.5)
    assert (stake2, mult2) == (5.0, 2.0)
    assert (stake4, mult4) == (5.0, 3.0)
    assert stake4 <= round(100.0 * MAX_STAKE_PCT, 2)


def test_compute_binary_stake_kelly_quarter_fixed_and_floor() -> None:
    """Valida 1/4 Kelly fixo (4.18%), piso de $1 e teto absoluto de 5%."""
    stake_100, mult_100 = _compute_binary_stake(100.0, 0.025, win_streak=0, sizing_mode="kelly_quarter")
    stake_streak, mult_streak = _compute_binary_stake(100.0, 0.025, win_streak=5, sizing_mode="kelly_quarter")
    stake_small, _ = _compute_binary_stake(20.0, 0.025, win_streak=0, sizing_mode="kelly_quarter")

    assert pytest.approx(0.0418) == KELLY_QUARTER_PCT
    assert (stake_100, mult_100) == (4.18, 1.0)
    assert (stake_streak, mult_streak) == (4.18, 1.0)
    assert stake_small == 1.0


def test_run_binary_d1_defaults_match_recommendations() -> None:
    """Garante defaults de 2.5% base e sizing_mode paroli na assinatura."""
    sig = inspect.signature(run_binary_d1)
    assert sig.parameters["base_pct"].default == pytest.approx(0.025)
    assert sig.parameters["sizing_mode"].default == "paroli"
