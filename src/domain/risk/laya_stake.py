"""Dimensionamento fixo do perfil demo do estudo Laya."""

from math import ceil, floor, isfinite
from typing import Any

from src.domain.models.laya_execution import LayaExecutionMode
from src.domain.risk.kelly_recovery import StakeSizing, bankroll_base_stake, exposure_pct, sizing_from_config
from src.domain.risk.laya_edge import has_positive_edge


def is_fixed_min_sizing(config: dict[str, Any]) -> bool:
    """Indica se o dimensionamento exige stake fixa minima sem escalonamento."""
    sizing_cfg = config.get("sizing") or {}
    return str(sizing_cfg.get("mode") or "").strip().lower() == "fixed_min"


def demo_stake_sizing(
    balance: float,
    payout_rate: float,
    config: dict[str, Any],
    mode: LayaExecutionMode,
    probability: float | None,
    minimum: float,
    *,
    pending_loss: float = 0.0,
    initial: bool = False,
    formal_study: bool = False,
) -> StakeSizing:
    """Calcula stake pelo dimensionamento configurado respeitando teto de 5%."""
    params = config.get("params", {})
    kelly_cfg = config.get("kelly", {})
    recovery_cfg = config.get("recovery", {})
    admissible_payout = (
        isfinite(payout_rate) and payout_rate > 0.0 and payout_rate >= float(params.get("min_payout_rate", 0.0))
    )
    raw_cap = balance * min(exposure_pct(pending_loss, config), 0.05)
    cap = floor(raw_cap * 100 + 1e-9) / 100 if isfinite(raw_cap) else 0.0
    if not (admissible_payout and 0.0 < minimum <= cap) or (formal_study and minimum > 1.0):
        return StakeSizing(0.0, 0.0, 0.0, payout_rate, 0.0, pending_loss, 0.0, 1, capped=True, source="SKIP")
    prob = float(probability) if probability is not None else 0.5
    if mode == "kelly" and (
        probability is None or not has_positive_edge(prob, payout_rate, float(kelly_cfg.get("min_edge", 0.0)))
    ):
        edge = prob * (1.0 + payout_rate) - 1.0
        return StakeSizing(0.0, 0.0, 0.0, payout_rate, edge, pending_loss, 0.0, 1, capped=False, source="SKIP")
    if is_fixed_min_sizing(config):
        edge = prob * (1.0 + payout_rate) - 1.0
        return StakeSizing(minimum, minimum, 0.0, payout_rate, edge, 0.0, 0.0, 1, capped=False, source="FIXED_MIN")
    if formal_study and cap >= 1.0:
        return StakeSizing(
            1.0, 1.0, 0.0, payout_rate, prob * (1.0 + payout_rate) - 1.0, 0.0, 0.0, 1, capped=False, source="BASE"
        )
    if formal_study:
        return StakeSizing(0.0, 0.0, 0.0, payout_rate, 0.0, 0.0, 0.0, 1, capped=True, source="SKIP")
    sizing = sizing_from_config(balance, prob, payout_rate, pending_loss, config, initial=initial)
    if sizing.stake > 0.0 or mode != "demo_probe":
        return sizing
    base_pct = float(kelly_cfg.get("base_pct", 0.0) or 0.0)
    base_amt = min(cap, max(minimum, bankroll_base_stake(balance, base_pct)) if base_pct > 0.0 else minimum)
    rec_on = bool(recovery_cfg.get("enabled", False)) and pending_loss > 0.0
    if not rec_on:
        return StakeSizing(
            base_amt,
            base_amt,
            sizing.kelly_raw,
            payout_rate,
            sizing.edge,
            pending_loss,
            0.0,
            1,
            capped=False,
            source="BASE",
        )
    rec_target = (
        pending_loss + (base_amt * payout_rate)
        if str(recovery_cfg.get("method", "")) == "loss_plus_win"
        else pending_loss
    )
    steps = max(1, ceil(rec_target / (payout_rate * cap)))
    portion = rec_target / steps
    stake = min(cap, ceil(max(base_amt, portion / payout_rate) * 100 - 1e-9) / 100)
    return StakeSizing(
        base_amt,
        stake,
        sizing.kelly_raw,
        payout_rate,
        sizing.edge,
        pending_loss,
        portion,
        steps,
        capped=pending_loss > cap * payout_rate,
        source="RECOVERY" if stake > base_amt else "BASE",
    )
