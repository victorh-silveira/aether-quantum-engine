"""Traducao causal dos indicadores e velas fechadas para narrativa tecnica Laya."""

from __future__ import annotations

from typing import Any

from src.domain.features.feature_vector import FeatureVector
from src.domain.indicators.technical_indicators import resolve_indicator_config
from src.domain.models.laya_execution import laya_cycle_granularity
from src.infrastructure.inference.rubric_config import RubricConfig, load_rubric_config


def build_technical_narrative(
    symbol: str,
    indicators: FeatureVector | dict[str, Any],
    candles: list[Any],
    config: dict[str, Any] | None = None,
    *,
    rubric: RubricConfig | None = None,
) -> str:
    """Converte FeatureVector e ultimas velas em evidencias com limiares versionados."""
    cfg = resolve_indicator_config(config)
    thr = (rubric if rubric is not None else load_rubric_config()).thresholds
    fv = indicators if isinstance(indicators, FeatureVector) else FeatureVector.from_legacy_snapshot(indicators)
    timeframe = f"M{laya_cycle_granularity(config or {}) // 60}"
    close = fv.close
    ema9 = fv.ema_8 if fv.ema_8 != 0.0 else close
    ema5 = fv.ema_3 if fv.ema_3 != 0.0 else ema9
    ema20 = fv.ema_15 if fv.ema_15 != 0.0 else close
    ema50 = fv.ema_50 if fv.ema_50 != 0.0 else close
    spread = fv.ema_15_50_spread_atr
    sl20 = fv.ema_15_slope_atr
    sl9 = fv.ema_8_slope_atr if fv.ema_8_slope_atr != 0.0 else sl20
    sl50 = fv.ema_50_slope_atr
    adx14 = fv.adx_8
    di_diff = fv.di_diff_8
    adx20 = fv.adx_12
    di_diff20 = fv.di_diff_12
    hurst = fv.hurst_24
    er10 = fv.efficiency_ratio_8
    dist20 = fv.distance_ema_15_atr
    clv = fv.clv
    macd_line = fv.macd_line
    macd_sig = fv.macd_signal
    hist = fv.macd_hist
    dhist = fv.macd_hist_delta
    rsi7 = fv.rsi_4
    rsi14 = fv.rsi_10
    stoch = fv.stoch_k
    stoch_d = fv.stoch_d
    cci = fv.cci_8
    cmo = fv.cmo_7
    wr = fv.williams_r_6
    roc = fv.roc_7
    roc3 = fv.roc_2 if fv.roc_2 != 0.0 else roc
    bb_pct = fv.bollinger_pct_b_16
    bb_w = fv.bollinger_width_16
    kc_pct = fv.keltner_pct_b
    squeeze = fv.squeeze
    atr14 = fv.atr_8
    atr_ratio = fv.atr_ratio
    streak = fv.streak
    body_atr = fv.body_atr
    up_wick = fv.upper_wick_atr
    lo_wick = fv.lower_wick_atr
    zscore = fv.zscore_36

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

    if bb_pct > thr["bollinger_overextended_upper"]:
        bb_s = "overextended above upper band"
    elif bb_pct < thr["bollinger_overextended_lower"]:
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
    squeeze_s = "on" if squeeze >= thr["squeeze_on_threshold"] else "off"
    macro = (
        "bullish background"
        if spread > spread_bias
        else ("bearish background" if spread < -spread_bias else "flat background")
    )

    exh: list[str] = []
    if (
        kc_pct >= thr["kc_upper"]
        or (bb_pct >= thr["bollinger_ext_upper"] and rsi7 >= thr["rsi_fast_ext_overbought"])
        or (streak >= thr["streak_ext_upper"] and rsi7 >= thr["rsi_fast_streak_overbought"])
    ):
        exh.append("upper extension")
    if (
        kc_pct <= thr["kc_lower"]
        or (bb_pct <= thr["bollinger_ext_lower"] and rsi7 <= thr["rsi_fast_ext_oversold"])
        or (streak <= thr["streak_ext_lower"] and rsi7 <= thr["rsi_fast_streak_oversold"])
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
