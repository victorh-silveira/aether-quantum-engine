"""Calculo causal de microestrutura intrabarra, eficiencia de Kaufman e Z-score rolante."""

from __future__ import annotations

from src.domain.models.market_data import Candle


def calc_microstructure(
    bars: list[Candle],
    atr_fast: float,
    ema20: float,
    zscore_win: int = 48,
    er_period: int = 10,
) -> tuple[float, float, float, int, int, float, float, float, float]:
    """Calcula corpo/pavios normalizados, direcao, streak, Z-score, CLV, ER e distEMA20."""
    last = bars[-1]
    rng = last.high - last.low
    norm = atr_fast if atr_fast > 1e-12 else max(rng, 1e-12)
    body_atr = abs(last.close - last.open) / norm
    upper_atr = (last.high - max(last.open, last.close)) / norm
    lower_atr = (min(last.open, last.close) - last.low) / norm
    c_dir = 1 if last.close > last.open else (-1 if last.close < last.open else 0)
    streak = 0
    if c_dir != 0:
        for bar in reversed(bars):
            b_dir = 1 if bar.close > bar.open else (-1 if bar.close < bar.open else 0)
            if b_dir != c_dir:
                break
            streak += c_dir
    roll_bars = bars[-max(2, zscore_win) :]
    sess_tps = [(b.high + b.low + b.close) / 3.0 for b in roll_bars]
    if len(sess_tps) >= 2:
        mean_s = sum(sess_tps) / len(sess_tps)
        std_s = (sum((x - mean_s) ** 2 for x in sess_tps) / len(sess_tps)) ** 0.5
        zscore = (last.close - mean_s) / std_s if std_s > 1e-12 else 0.0
    else:
        zscore = 0.0
    clv = max(-1.0, min(1.0, ((last.close - last.low) - (last.high - last.close)) / rng)) if rng > 1e-12 else 0.0
    lb = min(max(1, er_period), len(bars) - 1)
    net = abs(bars[-1].close - bars[-1 - lb].close) if lb > 0 else 0.0
    path = sum(abs(bars[k].close - bars[k - 1].close) for k in range(len(bars) - lb, len(bars))) if lb > 0 else 0.0
    er = (net / path) if path > 1e-12 else 0.0
    ema20_dist_atr = (last.close - ema20) / norm
    return body_atr, upper_atr, lower_atr, c_dir, streak, zscore, clv, er, ema20_dist_atr
