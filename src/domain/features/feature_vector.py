"""FeatureVector imutavel e versionado com nomes reais dos periodos M1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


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

_LEGACY_TO_SEMANTIC: dict[str, str] = {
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
    "rsi_7": "rsi_4",
    "rsi_14": "rsi_10",
    "macd_line": "macd_line",
    "macd_signal": "macd_signal",
    "macd_hist": "macd_hist",
    "macd_hist_delta": "macd_hist_delta",
    "stoch_k": "stoch_k",
    "stoch_d": "stoch_d",
    "cci_14": "cci_8",
    "cmo_14": "cmo_7",
    "williams_r": "williams_r_6",
    "roc_3": "roc_2",
    "roc_10": "roc_7",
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


@dataclass(frozen=True, slots=True)
class FeatureVector:
    """Representacao imutavel e versionada das features causais de uma fronteira M1."""

    feature_version: str
    ema_3: float = 0.0
    ema_8: float = 0.0
    ema_15: float = 0.0
    ema_21: float = 0.0
    ema_50: float = 0.0
    ema_15_50_spread_atr: float = 0.0
    ema_8_slope_atr: float = 0.0
    ema_15_slope_atr: float = 0.0
    ema_50_slope_atr: float = 0.0
    distance_ema_15_atr: float = 0.0
    rsi_4: float = 0.0
    rsi_10: float = 0.0
    macd_line: float = 0.0
    macd_signal: float = 0.0
    macd_hist: float = 0.0
    macd_hist_delta: float = 0.0
    stoch_k: float = 0.0
    stoch_d: float = 0.0
    cci_8: float = 0.0
    cmo_7: float = 0.0
    williams_r_6: float = 0.0
    roc_2: float = 0.0
    roc_7: float = 0.0
    atr_8: float = 0.0
    atr_34: float = 0.0
    atr_ratio: float = 0.0
    bollinger_pct_b_16: float = 0.0
    bollinger_width_16: float = 0.0
    keltner_pct_b: float = 0.0
    squeeze: float = 0.0
    zscore_36: float = 0.0
    adx_8: float = 0.0
    plus_di_8: float = 0.0
    minus_di_8: float = 0.0
    di_diff_8: float = 0.0
    adx_12: float = 0.0
    plus_di_12: float = 0.0
    minus_di_12: float = 0.0
    di_diff_12: float = 0.0
    hurst_24: float = 0.0
    efficiency_ratio_8: float = 0.0
    body_atr: float = 0.0
    upper_wick_atr: float = 0.0
    lower_wick_atr: float = 0.0
    clv: float = 0.0
    candle_dir: float = 0.0
    streak: float = 0.0

    @classmethod
    def from_legacy_snapshot(cls, snapshot: dict[str, Any]) -> FeatureVector:
        """Mapeia snapshot legado preservando valores exatos em nomes semanticos."""
        mapped: dict[str, float] = {}
        for legacy_key, semantic_key in _LEGACY_TO_SEMANTIC.items():
            if legacy_key in snapshot:
                mapped[semantic_key] = float(snapshot[legacy_key])
        return cls(feature_version=FEATURE_VERSION, **mapped)

    def to_dict(self) -> dict[str, float | str]:
        """Retorna dicionario serializavel com versao explicita."""
        return asdict(self)

    def to_family_dict(self, family: str) -> dict[str, float]:
        """Extrai apenas as features da familia informada para estudos de ablacao."""
        if family not in FEATURE_FAMILIES:
            raise ValueError(f"Familia de features desconhecida: {family}")
        return {name: float(getattr(self, name)) for name in FEATURE_FAMILIES[family]}
