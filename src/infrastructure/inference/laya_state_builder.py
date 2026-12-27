"""Construtor de estado causal Laya a partir de FeatureVector e velas fechadas."""

from __future__ import annotations

from typing import Any

from src.domain.features.feature_vector import FeatureVector
from src.domain.models.laya_execution import laya_contract_duration_seconds, laya_cycle_granularity
from src.domain.models.market_data import Candle
from src.infrastructure.inference.laya_context import _INFRA_SETTINGS_KEYS, sanitize_settings_context
from src.infrastructure.inference.laya_narrative import build_technical_narrative
from src.infrastructure.inference.laya_rubric import neutral_analysis


def compact_trading_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Mantem apenas parametros minimos de trading no contexto Laya."""
    cfg = sanitize_settings_context({k: v for k, v in (config or {}).items() if k not in _INFRA_SETTINGS_KEYS})
    return {
        "duration_m": laya_contract_duration_seconds(cfg) // 60,
        "signal_period_seconds": laya_cycle_granularity(config),
    }


def format_candles_summary(candles: list[Candle], limit: int = 8) -> list[dict[str, float | str]]:
    """Formata fechamentos, deltas e pavios das ultimas velas fechadas."""
    tail = candles[-max(1, limit) :]
    total = len(tail)
    return [
        {
            "t": f"t-{total - 1 - idx}" if idx < total - 1 else "t0",
            "c": round(bar.close, 3),
            "d": round(bar.close - bar.open, 3),
            "u": round(bar.high - max(bar.open, bar.close), 3),
            "l": round(min(bar.open, bar.close) - bar.low, 3),
            "clv": round(((bar.close - bar.low) - (bar.high - bar.close)) / (bar.high - bar.low), 2)
            if (bar.high - bar.low) > 1e-12
            else 0.0,
        }
        for idx, bar in enumerate(tail)
    ]


def build_laya_state(
    symbol: str,
    candles: list[Candle],
    indicators: FeatureVector | dict[str, Any],
    settings: dict,
    limit: int = 8,
    *,
    contract: bool = False,
) -> dict:
    """Monta a entrada causal comum ao dataset e ao motor de execucao."""
    tail = candles[-max(1, limit) :]
    fv = indicators if isinstance(indicators, FeatureVector) else FeatureVector.from_legacy_snapshot(indicators)
    return {
        "analysis": neutral_analysis(fv.to_canonical_dict())
        if contract
        else build_technical_narrative(symbol, fv, tail, config=settings),
        "recent_candles": format_candles_summary(candles, limit),
        "settings": compact_trading_settings(settings),
    }
