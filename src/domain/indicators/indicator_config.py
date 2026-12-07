"""Configuracao imutavel SSOT para periodos e janelas dos indicadores M5."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True, slots=True)
class IndicatorConfig:
    """Parametros multiescala calibrados para horizonte de 1 vela M5 (300s)."""

    bars_window: int = 250
    ema_ultra_fast: int = 5
    ema_fast: int = 9
    ema_mid: int = 20
    ema_mid_alt: int = 21
    ema_slow: int = 50
    slope_fast_lookback: int = 1
    slope_mid_lookback: int = 2
    slope_slow_lookback: int = 3
    rsi_fast: int = 5
    rsi_slow: int = 14
    macd_fast: int = 5
    macd_slow: int = 13
    macd_signal: int = 4
    stoch_period: int = 8
    stoch_smooth_k: int = 2
    stoch_smooth_d: int = 3
    cci_period: int = 10
    cmo_period: int = 9
    williams_r_period: int = 8
    roc_fast_period: int = 3
    roc_period: int = 9
    adx_fast: int = 10
    adx_slow: int = 14
    atr_fast: int = 10
    atr_slow: int = 50
    bollinger_period: int = 20
    bollinger_std: float = 2.0
    keltner_atr_mult: float = 1.5
    hurst_window: int = 32
    zscore_window: int = 48
    er_period: int = 10


_FLOAT_FIELDS = frozenset({"bollinger_std", "keltner_atr_mult"})
_VALID_FIELDS = frozenset(f.name for f in fields(IndicatorConfig))


def resolve_indicator_config(config: dict[str, Any] | None = None) -> IndicatorConfig:
    """Resolve configuracao de indicadores a partir de settings.json ou mapa direto."""
    if not isinstance(config, dict):
        return IndicatorConfig()
    nested = config.get("laya", {}).get("indicators") if isinstance(config.get("laya"), dict) else None
    raw = nested if isinstance(nested, dict) else config
    overrides: dict[str, int | float] = {}
    for key in _VALID_FIELDS:
        if key not in raw or raw[key] is None:
            continue
        if key in _FLOAT_FIELDS:
            val = float(raw[key])
            if val > 0.0:
                overrides[key] = val
        else:
            overrides[key] = max(1, int(raw[key]))
    return IndicatorConfig(**overrides)
