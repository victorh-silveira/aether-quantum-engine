"""Vetores dourados deterministicos por familia de indicadores do FeatureVector."""

from __future__ import annotations

import pytest

from src.domain.features.builder import compute_feature_vector
from src.domain.models.market_data import Candle


def _deterministic_candles(n: int = 250) -> list[Candle]:
    candles: list[Candle] = []
    price = 5000.0
    for i in range(n):
        delta = 0.35 if i % 3 != 0 else -0.15
        o = round(price, 4)
        c = round(price + delta, 4)
        h = round(max(o, c) + 0.20, 4)
        low = round(min(o, c) - 0.10, 4)
        candles.append(
            Candle(
                symbol="R_10",
                time=1_700_000_000 + i * 60,
                epoch=1_700_000_000 + i * 60,
                open=o,
                high=h,
                low=low,
                close=c,
            )
        )
        price = c
    return candles


def test_golden_vectors_by_feature_family() -> None:
    """Valida invariantes numericos de todas as 5 familias em serie deterministica."""
    fv = compute_feature_vector(_deterministic_candles(250))

    trend = fv.to_family_dict("trend")
    assert trend["ema_3"] > trend["ema_8"] > trend["ema_15"] > trend["ema_50"]
    assert trend["ema_15_50_spread_atr"] > 0.0

    momentum = fv.to_family_dict("momentum")
    assert 50.0 < momentum["rsi_10"] <= 100.0
    assert 0.0 <= momentum["stoch_k"] <= 100.0
    assert momentum["roc_7"] > 0.0

    volatility = fv.to_family_dict("volatility")
    assert volatility["atr_8"] > 0.0
    assert volatility["atr_34"] > 0.0
    assert volatility["squeeze"] in (0.0, 1.0)

    regime = fv.to_family_dict("regime")
    assert regime["adx_8"] > 0.0
    assert regime["di_diff_8"] == pytest.approx(regime["plus_di_8"] - regime["minus_di_8"], abs=1e-9)
    assert 0.0 <= regime["efficiency_ratio_8"] <= 1.0

    micro = fv.to_family_dict("microstructure")
    assert micro["body_atr"] > 0.0
    assert -1.0 <= micro["clv"] <= 1.0
    assert micro["candle_dir"] in (-1.0, 0.0, 1.0)
