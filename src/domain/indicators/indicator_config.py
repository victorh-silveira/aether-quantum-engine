"""Configuração imutável dos períodos e das janelas dos indicadores, em barras."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True, slots=True)
class IndicatorConfig:
    """Parâmetros multiescala preservados da configuração histórica M5."""

    bars_window: int = 250
    ema_ultra_fast: int = 3
    ema_fast: int = 8
    ema_mid: int = 15
    ema_mid_alt: int = 21
    ema_slow: int = 50
    slope_fast_lookback: int = 1
    slope_mid_lookback: int = 2
    slope_slow_lookback: int = 3
    rsi_fast: int = 4
    rsi_slow: int = 10
    macd_fast: int = 4
    macd_slow: int = 10
    macd_signal: int = 3
    stoch_period: int = 6
    stoch_smooth_k: int = 2
    stoch_smooth_d: int = 3
    cci_period: int = 8
    cmo_period: int = 7
    williams_r_period: int = 6
    roc_fast_period: int = 2
    roc_period: int = 7
    adx_fast: int = 8
    adx_slow: int = 12
    atr_fast: int = 8
    atr_slow: int = 34
    bollinger_period: int = 16
    bollinger_std: float = 2.0
    keltner_atr_mult: float = 1.4
    hurst_window: int = 24
    zscore_window: int = 36
    er_period: int = 8


_FLOAT_FIELDS = frozenset({"bollinger_std", "keltner_atr_mult"})
_VALID_FIELDS = frozenset(f.name for f in fields(IndicatorConfig))


def resolve_indicator_config(config: dict[str, Any] | None = None) -> IndicatorConfig:
    """Resolve configuracao de indicadores a partir de settings.json ou mapa direto."""
    if not isinstance(config, dict):
        return IndicatorConfig()
    nested = config.get("laya", {}).get("indicators") if isinstance(config.get("laya"), dict) else None
    raw = nested if isinstance(nested, dict) else config
    overrides: dict[str, Any] = {}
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
