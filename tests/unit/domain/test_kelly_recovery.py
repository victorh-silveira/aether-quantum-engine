"""Invariantes financeiras de Kelly, pisos e recuperacao por lucro realizado."""

import math

import pytest
from hypothesis import (
    given,
    strategies as st,
)

from src.domain.risk.kelly_recovery import size_kelly_recovery, sizing_from_config
from src.domain.risk.laya_stake import demo_stake_sizing
from src.domain.risk.risk_manager import RiskManager


def test_kelly_floor_positive_and_recovery():
    floor = size_kelly_recovery(1000, 0.50, 0.8)
    assert floor.stake == 0 and floor.source == "SKIP" and floor.kelly_raw < 0
    assert size_kelly_recovery(1000, 0.56, 0.8).source == "FLOOR"
    positive = size_kelly_recovery(1000, 0.60, 0.8)
    assert positive.stake == 25 and positive.source == "KELLY"
    recovery = size_kelly_recovery(1000, 0.56, 0.8, 100)
    assert recovery.recovery_steps == 3 and recovery.stake == 41.67
    assert recovery.source == "RECOVERY" and recovery.capped
    assert recovery.recovery_slice == pytest.approx(100 / 3)
    assert size_kelly_recovery(1000, 1, 0.8).stake == 50
    disabled = size_kelly_recovery(1000, 0.5, 0.8, 100, recovery_enabled=False)
    assert disabled.stake == 0 and disabled.recovery_slice == 0
    assert sizing_from_config(100, 0.5, 0.8, 0, {}).stake == 0
    base_capped = size_kelly_recovery(1000, 0.9, 0.8, fraction=0.25, max_base_pct=0.02)
    assert (
        base_capped.base_stake == 20
        and base_capped.stake == 20
        and base_capped.capped
        and base_capped.source == "KELLY"
    )
    rec_over_base = size_kelly_recovery(1000, 0.9, 0.8, 100, fraction=0.25, max_base_pct=0.02)
    assert rec_over_base.base_stake == 20 and rec_over_base.stake == 41.67 and rec_over_base.source == "RECOVERY"
    from_cfg = sizing_from_config(1000, 0.9, 0.8, 0, {"kelly": {"fraction": 0.08, "max_base_pct": 0.02}})
    assert from_cfg.stake == 20 and from_cfg.source == "KELLY"
    selective_skip = sizing_from_config(
        1000,
        0.52,
        0.78,
        100,
        {
            "params": {"min_stake_pct": 0.0, "max_stake_pct": 0.05},
            "kelly": {"mode": "kelly_selective", "floor_enabled": False, "fraction": 0.05, "max_base_pct": 0.0125},
            "recovery": {"enabled": False},
        },
    )
    assert selective_skip.stake == 0.0 and selective_skip.source == "SKIP" and selective_skip.base_stake == 0.0
    selective_hit = size_kelly_recovery(
        1000,
        0.65,
        0.78,
        0.0,
        min_pct=0.0,
        fraction=0.05,
        max_base_pct=0.0125,
        recovery_enabled=False,
        floor_enabled=False,
    )
    assert selective_hit.stake > 0.0 and selective_hit.source == "KELLY"


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((math.nan, 0.5, 0.8), {}),
        ((0, 0.5, 0.8), {}),
        ((100, 1.2, 0.8), {}),
        ((100, 0.5, 0), {}),
        ((100, 0.5, 0.8, -1), {}),
        ((100, 0.5, 0.8), {"max_pct": 0.06}),
        ((100, 0.5, 0.8), {"max_base_pct": 0.005}),
        ((100, 0.5, 0.8), {"max_base_pct": 0.06}),
        ((100, 0.5, 0.8), {"fraction": 0}),
        ((100, 0.5, 0.8), {"stake_min": 0.1}),
        ((10, 0.5, 0.8), {}),
    ],
)
def test_invalid_financial_inputs_never_create_order(args, kwargs):
    with pytest.raises(ValueError):
        size_kelly_recovery(*args, **kwargs)


@given(
    balance=st.floats(min_value=100, max_value=1e6, allow_nan=False),
    prob=st.floats(min_value=0, max_value=1, allow_nan=False),
    payout=st.floats(min_value=0.1, max_value=2, allow_nan=False),
    pending=st.floats(min_value=0, max_value=1e7, allow_nan=False),
)
def test_stake_always_respects_cap_and_floor(balance, prob, payout, pending):
    sized = size_kelly_recovery(balance, prob, payout, pending)
    if prob <= 1.0 / (1.0 + payout):
        assert sized.stake == 0
    else:
        assert balance * 0.01 - 1e-8 <= sized.stake <= balance * 0.05 + 1e-8
    assert sized.stake <= balance
    assert abs(sized.stake * 100 - round(sized.stake * 100)) < 1e-6


def test_pending_losses_partial_wins_duplicates_restore_and_reset():
    risk = RiskManager()
    risk.on_trade_settled(1, -100)
    risk.on_trade_settled(2, 30)
    assert risk.pending_loss == 70 and risk.recovery_losses == 1
    payload = risk.get_state()
    restored = RiskManager()
    restored.restore_state(payload)
    assert restored.on_trade_settled(1, -100) == 0
    assert restored.pending_loss == 70
    restored.on_trade_settled(3, 80)
    assert restored.pending_loss == 0 and restored.recovery_losses == 0
    restored.on_trade_settled(4, -10)
    restored.reset_session(1000)
    assert restored.pending_loss == 0 and restored.recovery_losses == 0
    restored.restore_state({"total_session_profit": -30})
    assert restored.pending_loss == 0


def test_kelly_selective_skips_when_base_cap_below_stake_min():
    """Quando floor_enabled=False e base_cap < stake_min, deve retornar SKIP (stake=0.0)."""
    sized = size_kelly_recovery(
        balance=50.0,
        probability=0.70,
        payout_rate=0.80,
        pending_loss=0.0,
        stake_min=1.0,
        min_pct=0.0,
        max_pct=0.05,
        fraction=0.25,
        max_base_pct=0.0125,
        recovery_enabled=False,
        floor_enabled=False,
    )
    assert sized.base_stake == 0.0
    assert sized.stake == 0.0
    assert sized.source == "SKIP"


def test_selective_session_starts_at_configured_base_then_scales_with_kelly():
    """Confere base exata na primeira ordem e escala posterior com edge positivo."""
    config = {
        "kelly": {"mode": "kelly_selective", "base_pct": 0.005, "fraction": 0.05, "max_base_pct": 0.0125},
        "recovery": {"enabled": False},
    }
    first = sizing_from_config(9877.28, 0.68, 0.78, 0, config, initial=True)
    assert first.stake == 49.39 and first.source == "BASE" and first.fixed_initial
    small = sizing_from_config(10000, 0.563, 0.78, 0, config)
    assert small.stake == 50 and small.source == "BASE" and not small.fixed_initial
    large = sizing_from_config(10000, 0.65, 0.78, 0, config)
    assert large.stake > 50 and large.source == "KELLY"
    assert sizing_from_config(10000, 0.90, 0.78, 0, config).stake == 125
    assert sizing_from_config(10000, 0.55, 0.78, 0, config, initial=True).stake == 0
    assert sizing_from_config(100, 0.68, 0.78, 0, config, initial=True).stake == 0
    rec_cfg = {**config, "recovery": {"enabled": True}}
    rec_hit = sizing_from_config(10000, 0.60, 0.78, 50.63, rec_cfg)
    assert rec_hit.source == "RECOVERY" and rec_hit.stake == 64.92 and rec_hit.recovery_steps == 1
    assert sizing_from_config(10000, 0.55, 0.78, 50.63, rec_cfg).stake == 0
    with pytest.raises(ValueError, match="limites"):
        sizing_from_config(10000, 0.60, 0.78, 0, {"kelly": {"base_pct": 0.005, "floor_enabled": True}})


def test_paroli_two_step_sizing_and_risk_manager_state():
    from src.domain.risk.risk_manager import RiskManager

    cfg = {
        "params": {"stake_min": 1.0, "min_stake_pct": 0.005, "max_stake_pct": 0.05},
        "kelly": {
            "mode": "kelly_selective",
            "floor_enabled": False,
            "fraction": 0.05,
            "base_pct": 0.005,
            "max_base_pct": 0.0125,
            "min_edge": 0.0,
        },
        "recovery": {"enabled": False},
        "paroli": {"enabled": True, "max_steps": 2},
    }
    rm = RiskManager(cfg)
    rm.set_initial_bankroll(10000.0)
    rm.register_open_contract(101, "R_10", 50.0)
    rm.on_trade_settled(101, 39.15, symbol="R_10")
    assert rm.paroli_step == 1 and rm.paroli_last_stake == 50.0 and rm.paroli_last_profit == 39.15

    step2 = sizing_from_config(
        10039.15,
        0.57,
        0.783,
        0.0,
        cfg,
        paroli_step=rm.paroli_step,
        paroli_last_stake=rm.paroli_last_stake,
        paroli_last_profit=rm.paroli_last_profit,
    )
    assert step2.source == "PAROLI" and step2.stake == 89.15 and step2.capped is False

    rm.register_open_contract(102, "R_10", 89.15)
    rm.on_trade_settled(102, 69.80, symbol="R_10")
    assert rm.paroli_step == 0 and rm.paroli_last_stake == 0.0 and rm.paroli_last_profit == 0.0

    capped_paroli = size_kelly_recovery(
        1000.0,
        0.57,
        0.783,
        0.0,
        min_pct=0.005,
        max_pct=0.05,
        fraction=0.05,
        max_base_pct=0.0125,
        recovery_enabled=False,
        floor_enabled=False,
        base_pct=0.005,
        min_edge=0.0,
        paroli_enabled=True,
        paroli_step=1,
        paroli_last_stake=40.0,
        paroli_last_profit=31.32,
    )
    assert capped_paroli.source == "PAROLI" and capped_paroli.stake == 50.0 and capped_paroli.capped is True

    rm.register_open_contract(103, "R_10", 50.0)
    rm.on_trade_settled(103, 39.15, symbol="R_10")
    saved = rm.get_state()
    restored = RiskManager(cfg)
    restored.restore_state(saved)
    assert restored.paroli_step == 1 and restored.paroli_last_stake == 50.0
    restored.reset_session(10000.0)
    assert restored.paroli_step == 0 and restored.paroli_last_stake == 0.0

    with pytest.raises(ValueError, match="invalidos"):
        size_kelly_recovery(1000.0, 0.54, 0.783, 0.0, paroli_step=-1)


def test_laya_demo_recovery_floors_cap_and_formal_study_uses_one_dollar():
    """Aplica o teto em centavos e preserva a stake fixa do estudo formal."""
    config = {
        "params": {"max_stake_pct": 0.05},
        "kelly": {"floor_enabled": False, "base_pct": 0.005},
        "recovery": {"enabled": True, "method": "loss_plus_win"},
    }
    operational = demo_stake_sizing(20.12, 0.8, config, "demo_probe", 0.52, 1.0, pending_loss=10.0)
    formal = demo_stake_sizing(1000.0, 0.8, config, "demo_probe", 0.52, 1.0, pending_loss=10.0, formal_study=True)
    insufficient = demo_stake_sizing(19.99, 0.8, config, "demo_probe", 0.52, 1.0, formal_study=True)
    assert operational.stake == 1.0
    assert (formal.stake, formal.pending_loss) == (1.0, 0.0)
    assert insufficient.stake == 0.0
