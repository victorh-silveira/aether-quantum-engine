"""Traducao causal dos indicadores e velas M5 para narrativa tecnica Laya."""

from __future__ import annotations

from typing import Any

from src.domain.indicators.technical_indicators import resolve_indicator_config


def build_technical_narrative(
    symbol: str,
    indicators: dict[str, Any],
    candles: list[Any],
    config: dict[str, Any] | None = None,
) -> str:
    """Converte indicadores M5 e ultimas velas em prosa tecnica concisa em ingles."""
    cfg = resolve_indicator_config(config)
    close = float(indicators.get("close", 0.0))
    ema9 = float(indicators.get("ema_9", close))
    ema5 = float(indicators.get("ema_5", 0.0)) or ema9
    ema20 = float(indicators.get("ema_20", close))
    ema50 = float(indicators.get("ema_50", close))
    spread = float(indicators.get("ema_spread_atr", 0.0))
    sl20 = float(indicators.get("ema20_slope", 0.0))
    sl9 = float(indicators.get("ema9_slope", sl20))
    sl50 = float(indicators.get("ema50_slope", 0.0))
    adx14 = float(indicators.get("adx_14", 0.0))
    di_diff = float(indicators.get("di_diff_14", 0.0))
    adx20 = float(indicators.get("adx_20", 0.0))
    di_diff20 = float(indicators.get("di_diff_20", 0.0))
    hurst = float(indicators.get("hurst_14", 0.5))
    macd_line = float(indicators.get("macd", 0.0))
    macd_sig = float(indicators.get("macd_signal", 0.0))
    hist = float(indicators.get("macd_hist", 0.0))
    dhist = float(indicators.get("macd_hist_delta", 0.0))
    rsi7 = float(indicators.get("rsi_7", 50.0))
    rsi14 = float(indicators.get("rsi_14", 50.0))
    stoch = float(indicators.get("stoch_k", 50.0))
    stoch_d = float(indicators.get("stoch_d", 50.0))
    cci = float(indicators.get("cci_14", 0.0))
    cmo = float(indicators.get("cmo_14", 0.0))
    wr = float(indicators.get("williams_r_14", -50.0))
    roc = float(indicators.get("roc_14", 0.0))
    roc3 = float(indicators.get("roc_3", roc))
    bb_pct = float(indicators.get("bollinger_pct_b", 0.5))
    bb_w = float(indicators.get("bollinger_width", 0.0))
    kc_pct = float(indicators.get("keltner_pct_b", 0.5))
    squeeze = float(indicators.get("squeeze", 0.0))
    atr14 = float(indicators.get("atr_14", 0.0))
    atr_ratio = float(indicators.get("atr_ratio", 1.0))
    c_dir = float(indicators.get("candle_dir", 0.0))
    streak = float(indicators.get("streak", 0.0))
    body_atr = float(indicators.get("body_atr", 0.0))
    up_wick = float(indicators.get("upper_wick_atr", 0.0))
    lo_wick = float(indicators.get("lower_wick_atr", 0.0))
    zscore = float(indicators.get("session_zscore", 0.0))

    if close > ema5 >= ema9 >= ema20 and sl20 > 0.0 and c_dir >= 0.0:
        trend = "bullish"
    elif close < ema5 <= ema9 <= ema20 and sl20 < 0.0 and c_dir <= 0.0:
        trend = "bearish"
    else:
        trend = "mixed/transition"
    price_pos = (
        "above EMA9/EMA20"
        if close > ema9 and close > ema20
        else ("below EMA9/EMA20" if close < ema9 and close < ema20 else "between EMA9/EMA20")
    )
    slope = "rising" if sl20 > 0.05 else ("falling" if sl20 < -0.05 else "flat")
    adx_s = "strong trend" if adx14 >= 25.0 else ("moderate trend" if adx14 >= 20.0 else "weak ranging")
    di_s = "buyers lead" if di_diff > 2.0 else ("sellers lead" if di_diff < -2.0 else "balanced DI")
    if hist > 0.0:
        macd_s = "bullish rising" if dhist > 0.0 else "bullish fading"
    elif hist < 0.0:
        macd_s = "bearish falling" if dhist < 0.0 else "bearish fading"
    else:
        macd_s = "neutral"
    is_overbought = rsi14 >= 65.0 or rsi7 >= 67.0 or bb_pct >= 0.85 or stoch >= 85.0 or cci >= 100.0
    is_oversold = rsi14 <= 35.0 or rsi7 <= 33.0 or bb_pct <= 0.15 or stoch <= 15.0 or cci <= -100.0
    if is_overbought and is_oversold:
        rsi_s = "mixed"
    elif is_overbought:
        rsi_s = "overbought"
    elif is_oversold:
        rsi_s = "oversold"
    else:
        rsi_s = "neutral"
    bb_s = (
        "overextended above upper band"
        if bb_pct >= 0.95
        else (
            "overextended below lower band"
            if bb_pct <= 0.05
            else ("near upper band" if bb_pct >= 0.8 else ("near lower band" if bb_pct <= 0.2 else "mid-band"))
        )
    )
    hurst_s = "trending" if hurst >= 0.56 else ("mean-reverting" if hurst <= 0.44 else "random")
    vol_s = "expanding" if atr_ratio >= 1.15 else ("compressed" if atr_ratio <= 0.85 else "normal")
    squeeze_s = "on" if squeeze >= 0.5 else "off"
    warnings_list: list[str] = []
    if close > ema20 and sl20 > 0.0 and close < ema9:
        warnings_list.append("pullback below EMA9")
    elif close < ema20 and sl20 < 0.0 and close > ema9:
        warnings_list.append("rebound above EMA9")
    if (close > ema20 or sl20 > 0.0) and c_dir < 0.0 and dhist < 0.0 and body_atr >= 0.40:
        warnings_list.append("strong bearish counter-impulse")
    elif (close < ema20 or sl20 < 0.0) and c_dir > 0.0 and dhist > 0.0 and body_atr >= 0.40:
        warnings_list.append("strong bullish counter-impulse")
    if up_wick >= 0.35 and up_wick > body_atr:
        warnings_list.append("upper rejection wick")
    if lo_wick >= 0.35 and lo_wick > body_atr:
        warnings_list.append("lower rejection wick")
    caution = f" Cautions: {', '.join(warnings_list)}." if warnings_list else ""
    seq = ", ".join(
        f"{'FLAT' if bar.close == bar.open else ('UP' if bar.close > bar.open else 'DOWN')}({bar.close - bar.open:+.2f})"
        for bar in candles
    )
    return (
        f"{symbol} M5 close={close:.2f}. "
        f"Trend: {trend} ({slope}, price {price_pos}), EMA{cfg.ema_ultra_fast}={ema5:.2f} "
        f"EMA{cfg.ema_fast}={ema9:.2f} EMA{cfg.ema_mid}={ema20:.2f} EMA{cfg.ema_slow}={ema50:.2f}, "
        f"sl{cfg.ema_fast}={sl9:+.2f} sl{cfg.ema_mid}={sl20:+.2f} sl{cfg.ema_slow}={sl50:+.2f}, spread={spread:+.2f}ATR. "
        f"Regime: {adx_s} (ADX{cfg.adx_fast}={adx14:.1f}, ADX{cfg.adx_slow}={adx20:.1f}), "
        f"{di_s} (dDI{cfg.adx_fast}={di_diff:+.1f}, dDI{cfg.adx_slow}={di_diff20:+.1f}), "
        f"Hurst={hurst:.2f} ({hurst_s}). "
        f"Momentum: MACD={macd_line:.2f}/{macd_sig:.2f} hist={hist:+.2f} ({macd_s}, dHist={dhist:+.2f}), "
        f"ROC{cfg.roc_fast_period}={roc3:+.2f}% ROC{cfg.roc_period}={roc:+.2f}%. "
        f"Oscillators: RSI{cfg.rsi_fast}={rsi7:.1f} RSI{cfg.rsi_slow}={rsi14:.1f} ({rsi_s}), Stoch={stoch:.1f}/{stoch_d:.1f}, "
        f"CCI={cci:.1f}, CMO={cmo:.1f}, WR={wr:.1f}. "
        f"Volatility: BB%B={bb_pct:.2f} ({bb_s}, BBw={bb_w * 100.0:.2f}%), KC%B={kc_pct:.2f} (squeeze={squeeze_s}), "
        f"ATR={atr14:.2f} (ratio={atr_ratio:.2f} {vol_s}). "
        f"Recent candles: {seq}. Streak={streak:+.0f}, body={body_atr:.2f}ATR, "
        f"wicks={up_wick:.2f}/{lo_wick:.2f}ATR, Z={zscore:+.2f}.{caution}"
    )
