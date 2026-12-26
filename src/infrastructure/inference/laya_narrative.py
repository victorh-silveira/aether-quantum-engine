"""Traducao causal dos indicadores e velas fechadas para narrativa tecnica Laya."""

from __future__ import annotations

from typing import Any

from src.domain.indicators.technical_indicators import resolve_indicator_config
from src.domain.models.laya_execution import laya_cycle_granularity
from src.infrastructure.inference.rubric_config import RubricConfig, load_rubric_config


def build_technical_narrative(
    symbol: str,
    indicators: dict[str, Any],
    candles: list[Any],
    config: dict[str, Any] | None = None,
    *,
    rubric: RubricConfig | None = None,
) -> str:
    """Converte indicadores e ultimas velas em evidencias com limiares versionados."""
    cfg = resolve_indicator_config(config)
    thr = (rubric if rubric is not None else load_rubric_config()).thresholds
    timeframe = f"M{laya_cycle_granularity(config or {}) // 60}"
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
    er10 = float(indicators.get("efficiency_ratio", 0.0))
    dist20 = float(indicators.get("ema20_dist_atr", 0.0))
    clv = float(indicators.get("clv", 0.0))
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
    streak = float(indicators.get("streak", 0.0))
    body_atr = float(indicators.get("body_atr", 0.0))
    up_wick = float(indicators.get("upper_wick_atr", 0.0))
    lo_wick = float(indicators.get("lower_wick_atr", 0.0))
    zscore = float(indicators.get("session_zscore", 0.0))

    spread_bias = thr["spread_atr_bias"]
    clv_strong = thr["clv_strong"]
    wick_small = thr["wick_small"]
    wick_reject = thr["wick_reject"]

    if close >= ema5 and (sl9 > 0.0 or dhist > 0.0):
        fast_bias = "bullish immediate flow"
    elif close <= ema5 and (sl9 < 0.0 or dhist < 0.0):
        fast_bias = "bearish immediate flow"
    else:
        fast_bias = "transitional immediate flow"

    if clv >= clv_strong and up_wick < wick_small:
        bar_q = "close near high with small upper wick"
    elif clv <= -clv_strong and lo_wick < wick_small:
        bar_q = "close near low with small lower wick"
    elif up_wick >= wick_reject:
        bar_q = "upper-wick rejection"
    elif lo_wick >= wick_reject:
        bar_q = "lower-wick rejection"
    else:
        bar_q = "neutral mid-range bar"

    if hist > 0.0:
        macd_s = "bullish rising" if dhist > 0.0 else "bullish fading"
    elif hist < 0.0:
        macd_s = "bearish falling" if dhist < 0.0 else "bearish fading"
    else:
        macd_s = "neutral"

    is_high_reading = (
        rsi14 >= thr["rsi_overbought"]
        or rsi7 >= thr["rsi_fast_overbought"]
        or bb_pct >= thr["bollinger_upper_extreme"]
        or stoch >= thr["stoch_overbought"]
        or cci >= thr["cci_overbought"]
    )
    is_low_reading = (
        rsi14 <= thr["rsi_oversold"]
        or rsi7 <= thr["rsi_fast_oversold"]
        or bb_pct <= thr["bollinger_lower_extreme"]
        or stoch <= thr["stoch_oversold"]
        or cci <= thr["cci_oversold"]
    )
    if is_high_reading and is_low_reading:
        rsi_s = "mixed"
    elif is_high_reading:
        rsi_s = (
            "high readings (bullish momentum)"
            if spread > spread_bias and hist > 0.0 and dhist >= 0.0
            else "high readings"
        )
    elif is_low_reading:
        rsi_s = (
            "low readings (bearish momentum)"
            if spread < -spread_bias and hist < 0.0 and dhist <= 0.0
            else "low readings"
        )
    else:
        rsi_s = "neutral"

    if bb_pct > 1.0:
        bb_s = "overextended above upper band"
    elif bb_pct < 0.0:
        bb_s = "overextended below lower band"
    elif bb_pct >= thr["bollinger_near_upper"]:
        bb_s = (
            "near upper band (bullish continuation)"
            if spread > spread_bias and dhist >= 0.0 and up_wick < wick_reject
            else "near upper band"
        )
    elif bb_pct <= thr["bollinger_near_lower"]:
        bb_s = (
            "near lower band (bearish continuation)"
            if spread < -spread_bias and dhist <= 0.0 and lo_wick < wick_reject
            else "near lower band"
        )
    else:
        bb_s = "mid-band"
    vol_s = (
        "expanding"
        if atr_ratio >= thr["atr_ratio_expanding"]
        else ("compressed" if atr_ratio <= thr["atr_ratio_compressed"] else "normal")
    )
    squeeze_s = "on" if squeeze >= 0.5 else "off"
    macro = (
        "bullish background"
        if spread > spread_bias
        else ("bearish background" if spread < -spread_bias else "flat background")
    )

    exh: list[str] = []
    if (
        kc_pct >= thr["kc_upper"]
        or (bb_pct >= thr["bollinger_ext_upper"] and rsi7 >= 70.0)
        or (streak >= 3.0 and rsi7 >= 68.0)
    ):
        exh.append("upper extension")
    if (
        kc_pct <= thr["kc_lower"]
        or (bb_pct <= thr["bollinger_ext_lower"] and rsi7 <= 30.0)
        or (streak <= -3.0 and rsi7 <= 32.0)
    ):
        exh.append("lower extension")
    if hurst <= thr["hurst_low"] and body_atr >= thr["body_atr_large_range"]:
        exh.append("large body in low-Hurst range")
    exh_txt = f" Range position: {'; '.join(exh)}." if exh else " Range position: inside extension thresholds."

    seq = ", ".join(
        f"{'FLAT' if bar.close == bar.open else ('UP' if bar.close > bar.open else 'DOWN')}({bar.close - bar.open:+.3f})"
        for bar in candles
    )
    tail = candles[-4:]
    changes = ", ".join(f"{cur.close - prev.close:+.3f}" for prev, cur in zip(tail[:-1], tail[1:], strict=True))
    return (
        f"{symbol} {timeframe} latest completed close={close:.3f}. Close-to-close changes (oldest first): [{changes}]. "
        f"Trend evidence: {macro}, spread={spread:+.2f}ATR, ADX{cfg.adx_fast}={adx14:.1f}, "
        f"dDI{cfg.adx_fast}={di_diff:+.1f}. "
        f"Immediate trigger: {fast_bias}, {bar_q} (CLV={clv:+.2f}, body={body_atr:.2f}ATR, "
        f"wicks={up_wick:.2f}/{lo_wick:.2f}ATR, streak={streak:+.0f})."
        f"{exh_txt} "
        f"Fast momentum: EMA{cfg.ema_ultra_fast}={ema5:.2f}, EMA{cfg.ema_fast}={ema9:.2f} "
        f"(sl{cfg.ema_fast}={sl9:+.2f}), MACD={macd_line:.2f}/{macd_sig:.2f} hist={hist:+.2f} "
        f"({macd_s}, dHist={dhist:+.2f}), ROC{cfg.roc_fast_period}={roc3:+.2f}% "
        f"ROC{cfg.roc_period}={roc:+.2f}%, RSI{cfg.rsi_fast}={rsi7:.1f} RSI{cfg.rsi_slow}={rsi14:.1f} "
        f"({rsi_s}), Stoch={stoch:.1f}/{stoch_d:.1f}, CCI={cci:.1f}, CMO={cmo:.1f}, WR={wr:.1f}. "
        f"Regime & Bands: Hurst={hurst:.2f}, ER{cfg.er_period}={er10:.2f}, BB%B={bb_pct:.2f} "
        f"({bb_s}, BBw={bb_w * 100.0:.2f}%), KC%B={kc_pct:.2f} (squeeze={squeeze_s}), "
        f"distEMA{cfg.ema_mid}={dist20:+.2f}ATR, ATR={atr14:.2f} (ratio={atr_ratio:.2f} {vol_s}), "
        f"ADX{cfg.adx_slow}={adx20:.1f} (dDI{cfg.adx_slow}={di_diff20:+.1f}). "
        f"(EMA{cfg.ema_mid}={ema20:.2f} EMA{cfg.ema_slow}={ema50:.2f}, "
        f"sl{cfg.ema_mid}={sl20:+.2f} sl{cfg.ema_slow}={sl50:+.2f}, Z={zscore:+.2f}). "
        f"Recent candles: {seq}."
    )
