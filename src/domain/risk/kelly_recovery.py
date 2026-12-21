"""Kelly fracionado e amortizacao por payout, adaptados da main 460c4f41."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from src.domain.risk.laya_edge import has_positive_edge


@dataclass(frozen=True, slots=True)
class StakeSizing:
    """Auditoria do dimensionamento, sem confundir piso com vantagem Kelly."""

    base_stake: float
    stake: float
    kelly_raw: float
    payout_rate: float
    edge: float
    pending_loss: float
    recovery_slice: float
    recovery_steps: int
    capped: bool
    source: str
    minimum_stake: float = 0.0
    fixed_initial: bool = False


def bankroll_base_stake(balance: float, base_pct: float) -> float:
    """Arredonda a base da banca para cima ao centavo."""
    return math.ceil(balance * base_pct * 100 - 1e-9) / 100


def size_kelly_recovery(
    balance: float,
    probability: float,
    payout_rate: float,
    pending_loss: float = 0.0,
    *,
    stake_min: float = 1.0,
    min_pct: float = 0.01,
    max_pct: float = 0.05,
    fraction: float = 0.25,
    max_base_pct: float | None = None,
    recovery_enabled: bool = True,
    floor_enabled: bool = True,
    base_pct: float = 0.0,
    initial: bool = False,
    min_edge: float = 0.0,
    paroli_enabled: bool = False,
    paroli_step: int = 0,
    paroli_last_stake: float = 0.0,
    paroli_last_profit: float = 0.0,
    recover_with_profit: bool = False,
) -> StakeSizing:
    """Aplica Kelly seletivo ou piso continuo e amortiza perdas sem multiplicacao geometrica."""
    eff_base_pct = max_pct if max_base_pct is None else max_base_pct
    values = (
        balance,
        probability,
        payout_rate,
        pending_loss,
        stake_min,
        min_pct,
        max_pct,
        fraction,
        eff_base_pct,
        base_pct,
        paroli_last_stake,
        paroli_last_profit,
    )
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Dimensionamento exige valores finitos")
    if (
        balance <= 0
        or payout_rate <= 0
        or pending_loss < 0
        or paroli_step < 0
        or paroli_last_stake < 0
        or paroli_last_profit < 0
        or not 0 <= probability <= 1
    ):
        raise ValueError("Saldo, payout ou probabilidade invalidos")
    low_pct = 0.01 if floor_enabled else 0.0
    if (
        stake_min < 1
        or not low_pct <= min_pct <= max_pct <= 0.05
        or not min_pct <= eff_base_pct <= max_pct
        or not 0 <= base_pct <= eff_base_pct
        or (base_pct > 0 and floor_enabled)
        or not 0 < fraction <= 1
    ):
        raise ValueError("Configuracao viola limites de dimensionamento")
    cap = math.floor(balance * max_pct * 100 + 1e-9) / 100
    base_cap = math.floor(balance * eff_base_pct * 100 + 1e-9) / 100
    floor = max(stake_min, math.ceil(balance * min_pct * 100 - 1e-9) / 100) if floor_enabled else 0.0
    if floor > cap:
        raise ValueError("Saldo insuficiente para piso e teto simultaneamente")
    edge = probability * (1 + payout_rate) - 1
    raw = edge / payout_rate
    configured_base = bankroll_base_stake(balance, base_pct)
    if not has_positive_edge(probability, payout_rate, min_edge) or cap == 0.0:
        return StakeSizing(
            0.0,
            0.0,
            raw,
            payout_rate,
            edge,
            pending_loss,
            0.0,
            1,
            capped=False,
            source="SKIP",
            minimum_stake=configured_base,
            fixed_initial=initial and base_pct > 0,
        )
    kelly = max(0.0, raw) * fraction * balance
    if base_pct > 0.0:
        target_base = configured_base if initial else max(configured_base, math.floor(kelly * 100 + 1e-9) / 100)
        candidate = min(base_cap, target_base)
        base = candidate if candidate >= max(stake_min, configured_base) else 0.0
    elif floor_enabled:
        base = min(base_cap, max(floor, math.floor(kelly * 100 + 1e-9) / 100))
    elif kelly < stake_min:
        base = 0.0
    else:
        cand = min(base_cap, math.floor(kelly * 100 + 1e-9) / 100)
        base = 0.0 if cand < stake_min else cand
    recovery_target = (
        (pending_loss + (base * payout_rate))
        if (recovery_enabled and pending_loss > 0.0 and recover_with_profit)
        else pending_loss
    )
    steps = max(1, math.ceil(recovery_target / (payout_rate * cap))) if recovery_enabled else 1
    portion = recovery_target / steps if recovery_enabled else 0.0
    paroli_active = (
        paroli_enabled and not recovery_enabled and base > 0.0 and paroli_step > 0 and paroli_last_stake > 0.0
    )
    paroli_target = (paroli_last_stake + paroli_last_profit) if paroli_active else 0.0
    target = max(base, portion / payout_rate)
    stake = min(cap, math.ceil(target * 100 - 1e-9) / 100)
    if paroli_active:
        paroli_stake = min(cap, math.floor(max(base, paroli_target) * 100 + 1e-9) / 100)
        stake = max(stake, paroli_stake)
    if not floor_enabled and base == 0.0:
        stake = 0.0
        source = "SKIP"
    elif stake > base:
        source = "PAROLI" if paroli_active and paroli_target > base else "RECOVERY"
    elif base_pct > 0 and base == configured_base:
        source = "BASE"
    elif floor_enabled and kelly <= floor:
        source = "FLOOR"
    else:
        source = "KELLY"
    return StakeSizing(
        base,
        stake,
        raw,
        payout_rate,
        edge,
        pending_loss,
        portion,
        steps,
        kelly > base_cap
        or (recovery_enabled and pending_loss > cap * payout_rate)
        or (paroli_active and paroli_target > cap),
        source,
        configured_base,
        initial and base_pct > 0,
    )


def exposure_pct(pending: float, config: dict[str, Any]) -> float:
    """Resolve o menor percentual antes de calcular as parcelas."""
    recovery = config.get("recovery", {})
    limit = float(config.get("params", {}).get("max_stake_pct", 0.05))
    if pending > 0 and recovery.get("enabled", True):
        pct = float(recovery.get("max_stake_pct", 0.05))
        if not 0 < pct <= 0.05:
            raise ValueError("Teto do Recovery inválido")
        limit = min(limit, pct)
    return limit


def sizing_from_config(
    balance: float,
    probability: float,
    rate: float,
    pending: float,
    config: dict[str, Any],
    *,
    initial: bool = False,
    paroli_step: int = 0,
    paroli_last_stake: float = 0.0,
    paroli_last_profit: float = 0.0,
) -> StakeSizing:
    """Resolve exclusivamente parametros de risco do SSOT."""
    params = config.get("params", {})
    kelly_cfg = config.get("kelly", {})
    raw_base_cap = kelly_cfg.get("max_base_pct")
    floor_enabled = bool(kelly_cfg.get("floor_enabled", kelly_cfg.get("mode") != "kelly_selective"))
    recovery_cfg = config.get("recovery", {})
    cap = exposure_pct(pending, config)
    return size_kelly_recovery(
        balance,
        probability,
        rate,
        pending,
        stake_min=float(params.get("stake_min", 1.0)),
        min_pct=float(params.get("min_stake_pct", 0.01 if floor_enabled else 0.0)),
        max_pct=cap,
        fraction=float(kelly_cfg.get("fraction", 0.25)),
        max_base_pct=None if raw_base_cap is None else min(cap, float(raw_base_cap)),
        recovery_enabled=bool(recovery_cfg.get("enabled", True)),
        floor_enabled=floor_enabled,
        base_pct=float(kelly_cfg.get("base_pct", 0.0)),
        initial=initial,
        min_edge=float(kelly_cfg.get("min_edge", 0.0)),
        paroli_enabled=bool(config.get("paroli", {}).get("enabled", False)),
        paroli_step=paroli_step,
        paroli_last_stake=paroli_last_stake,
        paroli_last_profit=paroli_last_profit,
        recover_with_profit=str(recovery_cfg.get("method", "")) == "loss_plus_win",
    )
