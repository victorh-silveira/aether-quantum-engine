"""Schema, familias e mapeamento legado do FeatureVector (fv-m1-v1)."""

from __future__ import annotations


class FeatureSchemaError(ValueError):
    """Erro estruturado de schema, versao ou causalidade de FeatureVector."""


FEATURE_VERSION = "fv-m1-v1"

FEATURE_FAMILIES: dict[str, tuple[str, ...]] = {
    "trend": (
        "ema_3",
        "ema_8",
        "ema_15",
        "ema_21",
        "ema_50",
        "ema_15_50_spread_atr",
        "ema_8_slope_atr",
        "ema_15_slope_atr",
        "ema_50_slope_atr",
        "distance_ema_15_atr",
    ),
    "momentum": (
        "rsi_4",
        "rsi_10",
        "macd_line",
        "macd_signal",
        "macd_hist",
        "macd_hist_delta",
        "stoch_k",
        "stoch_d",
        "cci_8",
        "cmo_7",
        "williams_r_6",
        "roc_2",
        "roc_7",
    ),
    "volatility": (
        "atr_8",
        "atr_34",
        "atr_ratio",
        "bollinger_pct_b_16",
        "bollinger_width_16",
        "keltner_pct_b",
        "squeeze",
        "zscore_36",
    ),
    "regime": (
        "adx_8",
        "plus_di_8",
        "minus_di_8",
        "di_diff_8",
        "adx_12",
        "plus_di_12",
        "minus_di_12",
        "di_diff_12",
        "hurst_24",
        "efficiency_ratio_8",
    ),
    "microstructure": (
        "body_atr",
        "upper_wick_atr",
        "lower_wick_atr",
        "clv",
        "candle_dir",
        "streak",
    ),
}

CANONICAL_FEATURE_ORDER: tuple[str, ...] = ("close",) + tuple(
    name for family_fields in FEATURE_FAMILIES.values() for name in family_fields
)

LEGACY_TO_SEMANTIC: dict[str, str] = {
    "close": "close",
    "ema_5": "ema_3",
    "ema_9": "ema_8",
    "ema_20": "ema_15",
    "ema_21": "ema_21",
    "ema_50": "ema_50",
    "ema_spread_atr": "ema_15_50_spread_atr",
    "ema9_slope": "ema_8_slope_atr",
    "ema20_slope": "ema_15_slope_atr",
    "ema50_slope": "ema_50_slope_atr",
    "dist_ema20_atr": "distance_ema_15_atr",
    "ema20_dist_atr": "distance_ema_15_atr",
    "rsi_7": "rsi_4",
    "rsi_14": "rsi_10",
    "macd": "macd_line",
    "macd_line": "macd_line",
    "macd_signal": "macd_signal",
    "macd_hist": "macd_hist",
    "macd_hist_delta": "macd_hist_delta",
    "stoch_k": "stoch_k",
    "stoch_d": "stoch_d",
    "cci_14": "cci_8",
    "cmo_14": "cmo_7",
    "williams_r": "williams_r_6",
    "williams_r_14": "williams_r_6",
    "roc_3": "roc_2",
    "roc_10": "roc_7",
    "roc_14": "roc_7",
    "atr_14": "atr_8",
    "atr_50": "atr_34",
    "atr_ratio": "atr_ratio",
    "bollinger_pct_b": "bollinger_pct_b_16",
    "bollinger_width": "bollinger_width_16",
    "keltner_pct_b": "keltner_pct_b",
    "squeeze": "squeeze",
    "session_zscore": "zscore_36",
    "adx_14": "adx_8",
    "plus_di_14": "plus_di_8",
    "minus_di_14": "minus_di_8",
    "di_diff_14": "di_diff_8",
    "adx_20": "adx_12",
    "plus_di_20": "plus_di_12",
    "minus_di_20": "minus_di_12",
    "di_diff_20": "di_diff_12",
    "hurst_14": "hurst_24",
    "efficiency_ratio": "efficiency_ratio_8",
    "body_atr": "body_atr",
    "upper_wick_atr": "upper_wick_atr",
    "lower_wick_atr": "lower_wick_atr",
    "clv": "clv",
    "candle_dir": "candle_dir",
    "streak": "streak",
}

LEGACY_NEUTRAL_DEFAULTS: dict[str, float] = {
    "rsi_4": 50.0,
    "rsi_10": 50.0,
    "stoch_k": 50.0,
    "stoch_d": 50.0,
    "williams_r_6": -50.0,
    "bollinger_pct_b_16": 0.5,
    "keltner_pct_b": 0.5,
    "hurst_24": 0.5,
    "atr_ratio": 1.0,
}
