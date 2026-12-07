"""Indicadores tecnicos causais unificados em velas fechadas (Polars/Python puro)."""

from __future__ import annotations

from math import log
from typing import Any

from src.domain.indicators.indicator_config import IndicatorConfig, resolve_indicator_config
from src.domain.indicators.snapshot import IndicatorSnapshot
from src.domain.models.market_data import Candle


__all__ = ["IndicatorConfig", "IndicatorSnapshot", "compute_indicators", "resolve_indicator_config"]


def _ema_series(values: list[float], span: int) -> list[float]:
    """Calcula serie EMA causal direta."""
    if not values:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [values[0]]
    for val in values[1:]:
        out.append(alpha * val + (1.0 - alpha) * out[-1])
    return out


def _true_range(curr: Candle, prev: Candle) -> float:
    """Calcula True Range entre a vela atual e o fechamento anterior."""
    return max(curr.high - curr.low, abs(curr.high - prev.close), abs(curr.low - prev.close))


def _wilder_atr(bars: list[Candle], period: int) -> float:
    """Calcula Average True Range causal pelo metodo Wilder."""
    if len(bars) < 2 or period <= 0:
        return 0.0
    trs = [_true_range(curr, prev) for prev, curr in zip(bars[:-1], bars[1:], strict=True)]
    if len(trs) < period:
        return sum(trs) / len(trs)
    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period
    return atr


def _wilder_adx(bars: list[Candle], period: int) -> tuple[float, float, float, float]:
    """Calcula (ADX, +DI, -DI, DI_diff) com seed classico de Wilder sem vies zero inicial."""
    if len(bars) <= period or period <= 0:
        return 0.0, 0.0, 0.0, 0.0
    trs, pdms, mdms = [], [], []
    for prev, cur in zip(bars[:-1], bars[1:], strict=True):
        trs.append(_true_range(cur, prev))
        up, dn = cur.high - prev.high, prev.low - cur.low
        pdms.append(up if (up > dn and up > 0.0) else 0.0)
        mdms.append(dn if (dn > up and dn > 0.0) else 0.0)
    sm_tr, sm_pdm, sm_mdm = sum(trs[:period]), sum(pdms[:period]), sum(mdms[:period])
    if sm_tr <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    pdi, mdi = 100.0 * sm_pdm / sm_tr, 100.0 * sm_mdm / sm_tr
    dxs = [(100.0 * abs(pdi - mdi) / (pdi + mdi)) if (pdi + mdi) > 1e-12 else 0.0]
    for tr, pdm, mdm in zip(trs[period:], pdms[period:], mdms[period:], strict=True):
        sm_tr = sm_tr - (sm_tr / period) + tr
        sm_pdm = sm_pdm - (sm_pdm / period) + pdm
        sm_mdm = sm_mdm - (sm_mdm / period) + mdm
        if sm_tr <= 1e-12:
            return 0.0, 0.0, 0.0, 0.0
        pdi, mdi = 100.0 * sm_pdm / sm_tr, 100.0 * sm_mdm / sm_tr
        dxs.append((100.0 * abs(pdi - mdi) / (pdi + mdi)) if (pdi + mdi) > 1e-12 else 0.0)
    if len(dxs) <= period:
        return sum(dxs) / len(dxs), pdi, mdi, pdi - mdi
    adx = sum(dxs[:period]) / period
    for val in dxs[period:]:
        adx = ((period - 1) * adx + val) / period
    return adx, pdi, mdi, pdi - mdi


def _calc_rsi(closes: list[float], period: int) -> float:
    """Calcula RSI causal com suavizacao de Wilder no periodo informado."""
    if len(closes) < period + 1:
        return 50.0
    deltas = [curr - prev for prev, curr in zip(closes[:-1], closes[1:], strict=True)]
    avg_g = sum(max(0.0, d) for d in deltas[:period]) / period
    avg_l = sum(max(0.0, -d) for d in deltas[:period]) / period
    for d in deltas[period:]:
        avg_g = ((period - 1) * avg_g + max(0.0, d)) / period
        avg_l = ((period - 1) * avg_l + max(0.0, -d)) / period
    if avg_l <= 1e-12:
        return 100.0 if avg_g > 0.0 else 50.0
    return 100.0 - (100.0 / (1.0 + avg_g / avg_l))


def _calc_macd(
    closes: list[float], fast_span: int = 5, slow_span: int = 13, sig_span: int = 4
) -> tuple[float, float, float, float]:
    """Calcula MACD rapido M5 e variacao do histograma."""
    if len(closes) < slow_span + sig_span:
        return 0.0, 0.0, 0.0, 0.0
    fast = _ema_series(closes, fast_span)
    slow = _ema_series(closes, slow_span)
    line = [f - s for f, s in zip(fast, slow, strict=True)]
    sig = _ema_series(line, sig_span)
    hist = line[-1] - sig[-1]
    hist_prev = line[-2] - sig[-2]
    return line[-1], sig[-1], hist, hist - hist_prev


def _calc_stochastic(bars: list[Candle], period: int = 8, smooth_k: int = 2, smooth_d: int = 3) -> tuple[float, float]:
    """Calcula Full Stochastic suavizado (%K lento e %D) causal."""
    need = smooth_k + smooth_d - 1
    if len(bars) < period + need - 1:
        return 50.0, 50.0
    raw_ks: list[float] = []
    for idx in range(len(bars) - need + 1, len(bars) + 1):
        win = bars[idx - period : idx]
        hh = max(b.high for b in win)
        ll = min(b.low for b in win)
        rng = hh - ll
        raw_ks.append(((win[-1].close - ll) / rng * 100.0) if rng > 1e-12 else 50.0)
    slow_ks = [sum(raw_ks[i : i + smooth_k]) / smooth_k for i in range(smooth_d)]
    return slow_ks[-1], sum(slow_ks) / smooth_d


def _calc_cci_cmo_wr_roc(
    bars: list[Candle],
    closes: list[float],
    cci_p: int = 10,
    cmo_p: int = 9,
    wr_p: int = 8,
    roc_p: int = 9,
    roc_fast_p: int = 3,
) -> tuple[float, float, float, float, float]:
    """Calcula CCI, CMO, Williams %R, ROC tatico e ROC rapido descolinearizados."""
    cci, wr, cmo, roc, roc_fast = 0.0, -50.0, 0.0, 0.0, 0.0
    if len(bars) >= cci_p:
        tps = [(b.high + b.low + b.close) / 3.0 for b in bars[-cci_p:]]
        mean_tp = sum(tps) / cci_p
        mdev = sum(abs(tp - mean_tp) for tp in tps) / cci_p
        cci = ((tps[-1] - mean_tp) / (0.015 * mdev)) if mdev > 1e-10 else 0.0
    if len(bars) >= wr_p:
        win = bars[-wr_p:]
        hh, ll = max(b.high for b in win), min(b.low for b in win)
        wr = (((hh - win[-1].close) / (hh - ll)) * -100.0) if (hh - ll) > 1e-10 else -50.0
    if len(closes) >= cmo_p + 1:
        deltas = [c - p for p, c in zip(closes[-cmo_p - 1 : -1], closes[-cmo_p:], strict=True)]
        gains, losses = sum(d for d in deltas if d > 0.0), sum(-d for d in deltas if d < 0.0)
        cmo = (((gains - losses) / (gains + losses)) * 100.0) if (gains + losses) > 1e-10 else 0.0
    if len(closes) >= roc_p + 1 and abs(closes[-roc_p - 1]) > 1e-10:
        roc = ((closes[-1] - closes[-roc_p - 1]) / closes[-roc_p - 1]) * 100.0
    if len(closes) >= roc_fast_p + 1 and abs(closes[-roc_fast_p - 1]) > 1e-10:
        roc_fast = ((closes[-1] - closes[-roc_fast_p - 1]) / closes[-roc_fast_p - 1]) * 100.0
    return cci, cmo, wr, roc, roc_fast


def _calc_bands_and_hurst(
    closes: list[float],
    ema20: float,
    atr_fast: float,
    bb_period: int = 20,
    bb_std: float = 2.0,
    kc_mult: float = 1.5,
    hurst_win: int = 32,
) -> tuple[float, float, float, float, float]:
    """Calcula Bollinger %B/Width, Keltner %B, Squeeze e Hurst R/S sobre log-retornos."""
    bb_b, bb_w, width = 0.5, 0.0, 0.0
    if len(closes) >= bb_period:
        win = closes[-bb_period:]
        mean = sum(win) / bb_period
        std = (sum((x - mean) ** 2 for x in win) / bb_period) ** 0.5
        width = 2.0 * bb_std * std
        bb_b = (win[-1] - (mean - bb_std * std)) / width if width > 1e-12 else 0.5
        bb_w = width / mean if abs(mean) > 1e-12 else 0.0
    kc_width = 2.0 * kc_mult * atr_fast
    kc_b = (closes[-1] - (ema20 - kc_mult * atr_fast)) / kc_width if kc_width > 1e-12 else 0.5
    squeeze = 1.0 if (len(closes) >= bb_period and kc_width > 1e-12 and width < kc_width) else 0.0
    hurst = 0.5
    if len(closes) >= 9:
        win_len = min(hurst_win, len(closes) - 1)
        rets = [
            log(closes[i] / closes[i - 1])
            for i in range(len(closes) - win_len, len(closes))
            if closes[i] > 0.0 and closes[i - 1] > 0.0
        ]
        if len(rets) >= 8:
            mean_r = sum(rets) / float(len(rets))
            devs = [r - mean_r for r in rets]
            cum, acc = [], 0.0
            for d in devs:
                acc += d
                cum.append(acc)
            r_span, s_std = max(cum) - min(cum), (sum(d * d for d in devs) / float(len(rets))) ** 0.5
            if r_span > 1e-10 and s_std > 1e-10:
                hurst = min(1.0, max(0.0, float(log(r_span / s_std) / log(float(len(rets))))))
    return bb_b, bb_w, kc_b, squeeze, hurst


def _calc_microstructure(
    bars: list[Candle], atr_fast: float, zscore_win: int = 48
) -> tuple[float, float, float, int, int, float]:
    """Calcula corpo/pavios normalizados, direcao, streak e Z-score rolante estacionario."""
    last = bars[-1]
    norm = atr_fast if atr_fast > 1e-12 else max(last.high - last.low, 1e-12)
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
    return body_atr, upper_atr, lower_atr, c_dir, streak, zscore


def compute_indicators(bars: list[Candle], config: dict[str, Any] | None = None) -> IndicatorSnapshot:
    """Calcula o pacote multiescala de indicadores causais sobre velas M5 fechadas."""
    if not bars:
        raise ValueError("lista de velas vazia para calculo de indicadores")
    cfg = resolve_indicator_config(config)
    closes = [b.close for b in bars]
    ema5_s = _ema_series(closes, cfg.ema_ultra_fast)
    ema9_s = _ema_series(closes, cfg.ema_fast)
    ema20_s = _ema_series(closes, cfg.ema_mid)
    ema21_s = _ema_series(closes, cfg.ema_mid_alt)
    ema50_s = _ema_series(closes, cfg.ema_slow)
    atr_f = _wilder_atr(bars, cfg.atr_fast)
    atr_s = _wilder_atr(bars, cfg.atr_slow)
    atr_norm = atr_f if atr_f > 1e-12 else 1.0
    sl9_lb = cfg.slope_fast_lookback + 1
    sl20_lb = cfg.slope_mid_lookback + 1
    sl50_lb = cfg.slope_slow_lookback + 1
    ema9_slope = (ema9_s[-1] - ema9_s[-sl9_lb]) / atr_norm if len(ema9_s) >= sl9_lb else 0.0
    ema20_slope = (ema20_s[-1] - ema20_s[-sl20_lb]) / atr_norm if len(ema20_s) >= sl20_lb else 0.0
    ema50_slope = (ema50_s[-1] - ema50_s[-sl50_lb]) / atr_norm if len(ema50_s) >= sl50_lb else 0.0
    macd, macd_sig, macd_hist, macd_delta = _calc_macd(closes, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    stoch_k, stoch_d = _calc_stochastic(bars, cfg.stoch_period, cfg.stoch_smooth_k, cfg.stoch_smooth_d)
    cci, cmo, wr, roc, roc_fast = _calc_cci_cmo_wr_roc(
        bars, closes, cfg.cci_period, cfg.cmo_period, cfg.williams_r_period, cfg.roc_period, cfg.roc_fast_period
    )
    adx_f, pdi_f, mdi_f, di_diff_f = _wilder_adx(bars, cfg.adx_fast)
    adx_s, pdi_s, mdi_s, di_diff_s = _wilder_adx(bars, cfg.adx_slow)
    bb_b, bb_w, kc_b, squeeze, hurst = _calc_bands_and_hurst(
        closes, ema20_s[-1], atr_f, cfg.bollinger_period, cfg.bollinger_std, cfg.keltner_atr_mult, cfg.hurst_window
    )
    body_atr, up_atr, lo_atr, c_dir, streak, zscore = _calc_microstructure(bars, atr_f, cfg.zscore_window)
    return IndicatorSnapshot(
        close=closes[-1],
        ema_9=ema9_s[-1],
        ema_20=ema20_s[-1],
        ema_21=ema21_s[-1],
        ema_50=ema50_s[-1],
        ema_spread_atr=(ema20_s[-1] - ema50_s[-1]) / atr_norm if atr_f > 1e-12 else 0.0,
        ema20_slope=ema20_slope,
        ema50_slope=ema50_slope,
        rsi_7=_calc_rsi(closes, cfg.rsi_fast),
        rsi_14=_calc_rsi(closes, cfg.rsi_slow),
        macd=macd,
        macd_signal=macd_sig,
        macd_hist=macd_hist,
        macd_hist_delta=macd_delta,
        stoch_k=stoch_k,
        stoch_d=stoch_d,
        cci_14=cci,
        cmo_14=cmo,
        williams_r_14=wr,
        roc_14=roc,
        adx_14=adx_f,
        plus_di_14=pdi_f,
        minus_di_14=mdi_f,
        di_diff_14=di_diff_f,
        adx_20=adx_s,
        di_diff_20=di_diff_s,
        plus_di_20=pdi_s,
        minus_di_20=mdi_s,
        atr_14=atr_f,
        atr_50=atr_s,
        atr_ratio=(atr_f / atr_s) if atr_s > 1e-12 else 1.0,
        bollinger_pct_b=bb_b,
        bollinger_width=bb_w,
        keltner_pct_b=kc_b,
        hurst_14=hurst,
        body_atr=body_atr,
        upper_wick_atr=up_atr,
        lower_wick_atr=lo_atr,
        candle_dir=c_dir,
        streak=streak,
        session_zscore=zscore,
        ema_5=ema5_s[-1],
        ema9_slope=ema9_slope,
        roc_3=roc_fast,
        squeeze=squeeze,
    )
