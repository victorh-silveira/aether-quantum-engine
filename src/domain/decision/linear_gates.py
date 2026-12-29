"""Politica de SKIPs e gates tecnicos para execucao linear MT5."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.domain.models.linear_order import LinearSide
from src.domain.models.market_data import Candle


@dataclass(frozen=True, slots=True)
class LinearGateConfig:
    """Parametros dos gates operacionais do motor linear MT5."""

    enabled: bool = False
    max_spread_bps: float = 1.5
    max_entry_drift_atr: float = 0.50
    min_ensemble_margin: float = 0.005
    require_consensus: bool = True
    conflict_margin: float = 0.0
    min_adx: float = 12.0
    max_atr_ratio: float = 2.5
    min_hurst: float = 0.42
    exhaustion_adx: float = 40.0
    require_ema_trend: bool = False
    min_zscore: float = 0.0


def compute_zscore_20(candles: Sequence[Candle]) -> float:
    """Calcula z-score do fechamento atual em relacao as 20 velas anteriores."""
    if len(candles) < 21:
        return 0.0
    window = [float(c.close) for c in candles[-21:-1]]
    mu = sum(window) / 20.0
    var = sum((x - mu) ** 2 for x in window) / 20.0
    sd = math.sqrt(var)
    if sd <= 1e-12:
        return 0.0
    return (float(candles[-1].close) - mu) / sd


@dataclass(frozen=True, slots=True)
class LinearGateResult:
    """Resultado deterministico da avaliacao dos gates lineares."""

    allowed: bool
    reason: str
    detail: str = ""


def evaluate_linear_gates(
    *,
    config: LinearGateConfig,
    spread_bps: float,
    laya_side: LinearSide,
    logl2_side: LinearSide | None,
    ensemble_prob_up: float,
    indicators: dict[str, float],
    laya_prob_call: float = 0.5,
    logl2_prob_up: float | None = None,
    entry_drift_atr: float = 0.0,
) -> LinearGateResult:
    """Avalia tendencia EMA20/50, spread, deslocamento, conflito, margem, ADX, ATR ratio e Hurst."""
    if config.require_ema_trend:
        ema20 = float(indicators.get("ema_20", 0.0))
        ema50 = float(indicators.get("ema_50", 0.0))
        if ema20 > 0.0 and ema50 > 0.0:
            ens_side = LinearSide.LONG if ensemble_prob_up >= 0.5 else LinearSide.SHORT
            trend_side = LinearSide.LONG if ema20 >= ema50 else LinearSide.SHORT
            if ens_side is not trend_side:
                return LinearGateResult(
                    allowed=False,
                    reason="contra_tendencia_ema",
                    detail=f"dir={ens_side.value} ema20={ema20:.4f} ema50={ema50:.4f}",
                )
    if not config.enabled:
        return LinearGateResult(allowed=True, reason="gates_desativados", detail="enabled=false")
    if spread_bps > config.max_spread_bps:
        return LinearGateResult(
            allowed=False, reason="spread_acima_limite", detail=f"sp={spread_bps:.2f}>{config.max_spread_bps:.2f}"
        )
    if config.max_entry_drift_atr > 0.0 and entry_drift_atr > config.max_entry_drift_atr:
        return LinearGateResult(
            allowed=False,
            reason="preco_deslocado",
            detail=f"drift={entry_drift_atr:.2f}atr>{config.max_entry_drift_atr:.2f}atr",
        )
    if config.require_consensus and logl2_side is not None and logl2_side is not laya_side:
        laya_strong = abs(laya_prob_call - 0.5) >= config.conflict_margin
        logl2_strong = logl2_prob_up is not None and abs(logl2_prob_up - 0.5) >= config.conflict_margin
        if config.conflict_margin <= 0.0 or (laya_strong and logl2_strong):
            log_pct = (logl2_prob_up if logl2_prob_up is not None else 0.5) * 100.0
            return LinearGateResult(
                allowed=False,
                reason="conflito_forte_laya_logl2",
                detail=f"laya={laya_prob_call * 100:.2f}% logl2={log_pct:.2f}%",
            )
    margin = abs(ensemble_prob_up - 0.5)
    if margin < config.min_ensemble_margin:
        return LinearGateResult(
            allowed=False,
            reason="margem_insuficiente",
            detail=f"margem={margin * 100:.2f}pp<{config.min_ensemble_margin * 100:.2f}pp",
        )
    adx_val = float(indicators.get("adx_14", 0.0))
    if adx_val < config.min_adx:
        return LinearGateResult(allowed=False, reason="adx_lateral", detail=f"adx={adx_val:.2f}<{config.min_adx:.2f}")
    atr_ratio = float(indicators.get("atr_ratio", 1.0))
    if atr_ratio > config.max_atr_ratio:
        return LinearGateResult(
            allowed=False, reason="volatilidade_extrema", detail=f"atr_r={atr_ratio:.2f}>{config.max_atr_ratio:.2f}"
        )
    hurst_val = float(indicators.get("hurst_14", 0.5))
    if hurst_val < config.min_hurst:
        return LinearGateResult(
            allowed=False, reason="hurst_ruidoso", detail=f"h={hurst_val:.2f}<{config.min_hurst:.2f}"
        )
    if config.exhaustion_adx > 0.0 and adx_val >= config.exhaustion_adx:
        ens_side = LinearSide.LONG if ensemble_prob_up >= 0.5 else LinearSide.SHORT
        rsi7 = float(indicators.get("rsi_7", 50.0))
        bb = float(indicators.get("bollinger_pct_b", 0.5))
        short_ex = ens_side is LinearSide.SHORT and rsi7 < 35.0 and bb < 0.25
        long_ex = ens_side is LinearSide.LONG and rsi7 > 65.0 and bb > 0.75
        if short_ex or long_ex:
            return LinearGateResult(
                allowed=False,
                reason="exaustao_tendencia",
                detail=f"adx={adx_val:.1f} rsi7={rsi7:.1f} bb={bb:.2f}",
            )
    return LinearGateResult(allowed=True, reason="ok", detail="todos_gates_aprovados")
