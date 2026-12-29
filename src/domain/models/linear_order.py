"""Modelos de dominio puro para operacoes lineares (Forex ECN / Deriv MT5)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any


class LinearSide(Enum):
    """Direcao operacional de uma posicao linear."""

    LONG = "LONG"
    SHORT = "SHORT"


H1_INDICATOR_OVERRIDES: dict[str, int] = {
    "ema_ultra_fast": 5,
    "ema_fast": 9,
    "ema_mid": 20,
    "ema_mid_alt": 21,
    "ema_slow": 50,
    "rsi_fast": 7,
    "rsi_slow": 14,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "stoch_period": 14,
    "stoch_smooth_k": 3,
    "stoch_smooth_d": 3,
    "cci_period": 14,
    "cmo_period": 14,
    "williams_r_period": 14,
    "roc_fast_period": 3,
    "roc_period": 12,
    "adx_fast": 14,
    "adx_slow": 20,
    "atr_fast": 14,
    "atr_slow": 50,
    "bollinger_period": 20,
    "er_period": 14,
}


@dataclass(frozen=True, slots=True)
class LinearOrderRequest:
    """Solicitacao de abertura de ordem linear com stop win e stop loss."""

    symbol: str
    side: LinearSide
    volume_lots: float
    entry_price: float
    take_profit_price: float
    spread_bps: float
    signal_probability: float
    model_version: str
    stop_loss_price: float | None = None


@dataclass(frozen=True, slots=True)
class LinearPosition:
    """Posicao linear aberta aguardando encerramento por horizonte, TP ou SL."""

    position_id: str
    symbol: str
    side: LinearSide
    volume_lots: float
    entry_price: float
    take_profit_price: float
    opened_at_epoch: int
    spread_bps: float
    stop_loss_price: float | None = None


@dataclass(frozen=True, slots=True)
class LinearTradeOutcome:
    """Resultado liquidado de uma operacao linear em bps e USD."""

    position_id: str
    symbol: str
    side: LinearSide
    entry_price: float
    exit_price: float
    volume_lots: float
    gross_bps: float
    net_bps: float
    pnl_usd: float
    closed_at_epoch: int
    exit_reason: str


def compute_linear_pnl(
    side: LinearSide,
    entry_price: float,
    exit_price: float,
    notional_usd: float,
    spread_bps: float,
) -> tuple[float, float, float]:
    """Calcula retorno bruto (bps), liquido de spread (bps) e PnL em USD."""
    values = (entry_price, exit_price, notional_usd, spread_bps)
    if (
        not all(math.isfinite(x) for x in values)
        or entry_price <= 0.0
        or exit_price <= 0.0
        or notional_usd <= 0.0
        or spread_bps < 0.0
    ):
        raise ValueError("Parametros invalidos para calculo de PnL linear")
    sign = 1.0 if side is LinearSide.LONG else -1.0
    gross_bps = sign * ((exit_price - entry_price) / entry_price) * 10000.0
    net_bps = gross_bps - spread_bps
    pnl_usd = notional_usd * (net_bps / 10000.0)
    return gross_bps, net_bps, pnl_usd


def compute_target_volume_lots(
    *,
    balance: float,
    remaining_profit_target_usd: float,
    profit_per_lot_usd: float,
    margin_per_lot_usd: float,
    max_risk_pct: float = 0.05,
    volume_min: float = 0.01,
    volume_step: float = 0.01,
    volume_max: float = 100.0,
) -> float:
    """Calcula o melhor lote para atingir a meta de lucro sem exceder o teto de 5%."""
    if not 0.0 < max_risk_pct <= 0.05 or balance <= 0.0:
        raise ValueError("Parametros de risco invalidos para dimensionamento de lote")
    if remaining_profit_target_usd <= 0.0 or profit_per_lot_usd <= 0.0:
        return 0.0
    raw = remaining_profit_target_usd / profit_per_lot_usd
    if margin_per_lot_usd > 0.0:
        raw = min(raw, (balance * max_risk_pct) / margin_per_lot_usd)
    if volume_max > 0.0:
        raw = min(raw, volume_max)
    lots = round(math.floor((raw + 1e-12) / volume_step) * volume_step, 4) if volume_step > 0.0 else round(raw, 4)
    if lots < volume_min:
        fits_margin = margin_per_lot_usd <= 0.0 or (volume_min * margin_per_lot_usd <= balance * max_risk_pct)
        fits_max = volume_max <= 0.0 or volume_min <= volume_max
        return float(volume_min) if (fits_margin and fits_max) else 0.0
    return float(lots)


def compute_recovery_profit_target(
    *,
    initial_balance: float,
    remaining_profit_usd: float,
    pending_loss_usd: float,
    base_profit_pct: float = 0.005,
    recovery_mode: str = "recovery_capped",
    win_streak: int = 0,
) -> float:
    """Calcula alvo segmentado em USD conforme a fatia base e modo de recovery."""
    if base_profit_pct <= 0.0:
        raise ValueError("base_profit_pct deve ser positivo")
    if remaining_profit_usd <= 0.0:
        return 0.0
    base_slice = initial_balance * base_profit_pct
    if recovery_mode == "anti_martingale":
        mult = min(3.0, 1.0 + 0.5 * max(0, win_streak))
        return min(remaining_profit_usd, base_slice * mult)
    if recovery_mode == "recovery_capped":
        raw = base_slice + (0.50 * pending_loss_usd) if pending_loss_usd > 0.0 else base_slice
        return min(remaining_profit_usd, raw)
    if recovery_mode == "loss_plus_win":
        return min(remaining_profit_usd, base_slice + pending_loss_usd)
    if recovery_mode == "fixed":
        return min(remaining_profit_usd, base_slice)
    raise ValueError(f"Modo de recovery desconhecido: {recovery_mode}")


def compute_linear_tp_sl_prices(
    *,
    entry: float,
    side: LinearSide,
    atr_val: float,
    take_profit_bps: float,
    stop_loss_bps: float,
    tp_atr_mult: float,
    sl_atr_mult: float,
) -> tuple[float, float | None]:
    """Calcula precos de TP e SL por ATR ou bps fixo conforme direcao."""
    sign = 1.0 if side is LinearSide.LONG else -1.0
    use_atr = tp_atr_mult > 0.0 and atr_val > 0.0
    tp_bps = (atr_val * tp_atr_mult / entry) * 10000.0 if use_atr else take_profit_bps
    sl_bps = (atr_val * sl_atr_mult / entry) * 10000.0 if use_atr else stop_loss_bps
    tp = round(entry * (1.0 + sign * (tp_bps / 10000.0)), 5)
    sl = round(entry * (1.0 - sign * (sl_bps / 10000.0)), 5) if sl_bps > 0.0 else None
    return tp, sl


def compute_linear_stake_sizing(
    *,
    balance: float,
    initial_balance: float,
    remaining_profit_usd: float,
    pending_loss_usd: float,
    base_profit_pct: float,
    recovery_mode: str,
    win_streak: int,
    risk_pct: float,
    profit_1lot: float,
    margin_1lot: float,
    vmin: float,
    vstep: float,
    vmax: float,
) -> tuple[float, float, str]:
    """Calcula alvo em USD, lote normalizado e rotulo de stake respeitando teto de 5%."""
    target_usd = compute_recovery_profit_target(
        initial_balance=initial_balance,
        remaining_profit_usd=remaining_profit_usd,
        pending_loss_usd=pending_loss_usd,
        base_profit_pct=base_profit_pct,
        recovery_mode=recovery_mode,
        win_streak=win_streak,
    )
    eff_risk = min(risk_pct, 0.025) if (recovery_mode == "recovery_capped" and pending_loss_usd > 0.0) else risk_pct
    lots = compute_target_volume_lots(
        balance=balance,
        remaining_profit_target_usd=target_usd,
        profit_per_lot_usd=profit_1lot,
        margin_per_lot_usd=margin_1lot,
        max_risk_pct=eff_risk,
        volume_min=vmin,
        volume_step=vstep,
        volume_max=vmax,
    )
    if recovery_mode == "anti_martingale" and win_streak > 0:
        label = "PAROLI"
    else:
        label = "RECUPERACAO" if pending_loss_usd > 0.0 else "NORMAL"
    return target_usd, lots, label


def build_linear_cycle_settings(
    settings: dict[str, object],
    granularity_seconds: int,
) -> tuple[dict[str, object] | None, dict[str, object]]:
    """Monta configuracoes de indicadores e ciclo Laya respeitando timeframe."""
    raw_laya = settings.get("laya")
    laya_cfg: dict[str, object] = dict(raw_laya) if isinstance(raw_laya, dict) else {}
    raw_ind = laya_cfg.get("indicators")
    ind_cfg: dict[str, object] | None = dict(raw_ind) if isinstance(raw_ind, dict) else None
    resolved_ind = {**(ind_cfg or {}), **H1_INDICATOR_OVERRIDES} if granularity_seconds >= 1800 else ind_cfg
    raw_dh = settings.get("data_handler")
    dh_cfg: dict[str, object] = dict(raw_dh) if isinstance(raw_dh, dict) else {}
    cycle_laya = {**laya_cfg, "indicators": resolved_ind} if resolved_ind is not None else laya_cfg
    cycle_settings: dict[str, object] = {
        **settings,
        "laya": cycle_laya,
        "data_handler": {**dh_cfg, "micro_granularity": granularity_seconds},
    }
    return resolved_ind, cycle_settings


def compute_linear_ensemble_side(
    prob_call: float,
    logl2_prob_up: float | None,
) -> tuple[float, LinearSide, float, LinearSide | None]:
    """Combina probabilidade Laya (20%) e LogL2 (80%) retornando (score_long, side, prob_final, logl2_side)."""
    if logl2_prob_up is None:
        side = LinearSide.LONG if prob_call >= 0.5 else LinearSide.SHORT
        prob_final = prob_call if side is LinearSide.LONG else 1.0 - prob_call
        return prob_call, side, prob_final, None
    logl2_side = LinearSide.LONG if logl2_prob_up >= 0.5 else LinearSide.SHORT
    score_long = 0.20 * prob_call + 0.80 * logl2_prob_up
    side = LinearSide.LONG if score_long >= 0.5 else LinearSide.SHORT
    prob_final = score_long if side is LinearSide.LONG else 1.0 - score_long
    return score_long, side, prob_final, logl2_side


def log_linear_snapshot(logger: Any, pfx: str, snap: Any) -> None:
    """Emite resumo compacto de preco e indicadores do ciclo MT5."""
    logger.info("%s PRECO    | c=%.2f | e9=%.2f | e20=%.2f", pfx, snap.close, snap.ema_9, snap.ema_20)
    logger.info(
        "%s IND      | rsi7=%.2f | rsi14=%.2f | adx=%.2f | atr=%.2f",
        pfx,
        snap.rsi_7,
        snap.rsi_14,
        snap.adx_14,
        snap.atr_14,
    )
    logger.info("%s IND      | bb=%.2f | hurst=%.2f | e50=%.2f", pfx, snap.bollinger_pct_b, snap.hurst_14, snap.ema_50)
