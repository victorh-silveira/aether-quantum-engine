"""Construtor causal de FeatureVector a partir de velas M1 fechadas."""

from __future__ import annotations

from typing import Any

from src.domain.features.feature_vector import FeatureVector
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.laya_execution import laya_cycle_granularity
from src.domain.models.market_data import Candle


def compute_feature_vector(
    candles: list[Candle],
    config: dict[str, Any] | None = None,
    *,
    boundary_epoch: int | None = None,
    feature_timestamp_epoch: float | None = None,
) -> FeatureVector:
    """Calcula indicadores causais e retorna FeatureVector versionado e validado."""
    snapshot = compute_indicators(candles, config)
    gran = laya_cycle_granularity(config or {})
    inferred_boundary = int(candles[-1].epoch) + gran if candles else 0
    eff_boundary = inferred_boundary if boundary_epoch is None else boundary_epoch
    eff_ts = float(eff_boundary) if feature_timestamp_epoch is None else feature_timestamp_epoch
    return FeatureVector.from_legacy_snapshot(
        snapshot.to_dict(),
        strict=True,
        boundary_epoch=eff_boundary,
        feature_timestamp_epoch=eff_ts,
    )
