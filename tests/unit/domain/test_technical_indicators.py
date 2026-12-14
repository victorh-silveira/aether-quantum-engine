"""Testes unitarios para indicadores tecnicos causais unificados."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.domain.indicators.technical_indicators import (
    IndicatorConfig,
    IndicatorSnapshot,
    _calc_bands_and_hurst,
    _calc_cci_cmo_wr_roc,
    _calc_macd,
    _calc_rsi,
    _calc_stochastic,
    _ema_series,
    _wilder_adx,
    _wilder_atr,
    compute_indicators,
    resolve_indicator_config,
)
from src.domain.models.market_data import Candle


def _make_candles(count: int = 80, *, step: float = 1.2, base_epoch: int = 1_764_000_000) -> list[Candle]:
    """Gera serie sintetica de velas M5 fechadas."""
    candles: list[Candle] = []
    price = 6500.0
    for idx in range(count):
        delta = step if idx % 5 != 3 else -step * 0.4
        op = price
        cl = price + delta
        hi = max(op, cl) + 0.5
        lo = min(op, cl) - 0.5
        ep = base_epoch + idx * 300
        candles.append(Candle("R_10", op, hi, lo, cl, datetime.fromtimestamp(ep, tz=UTC), ep))
        price = cl
    return candles


def test_resolve_indicator_config_variants():
    assert resolve_indicator_config(None) == IndicatorConfig()
    nested = resolve_indicator_config(
        {"laya": {"indicators": {"macd_fast": 6, "keltner_atr_mult": 1.75, "bollinger_std": None, "hurst_window": 0}}}
    )
    assert nested.macd_fast == 6
    assert nested.keltner_atr_mult == pytest.approx(1.75)
    assert nested.bollinger_std == pytest.approx(2.0)
    assert nested.hurst_window == 1
    direct = resolve_indicator_config({"ema_ultra_fast": 4, "keltner_atr_mult": -1.0})
    assert direct.ema_ultra_fast == 4
    assert direct.keltner_atr_mult == pytest.approx(1.4)


def test_compute_indicators_full_snapshot():
    candles = _make_candles(80, step=1.5)
    snap = compute_indicators(candles)
    assert isinstance(snap, IndicatorSnapshot)
    as_dict = snap.to_dict()
    assert snap.close == candles[-1].close
    assert snap.ema_5 > snap.ema_9 > snap.ema_50
    assert snap.ema9_slope > 0.0
    assert snap.roc_3 > 0.0
    assert snap.rsi_14 > 50.0
    assert snap.adx_14 > 0.0
    assert snap.atr_14 > 0.0
    assert 0.0 <= snap.hurst_14 <= 1.0
    assert snap.hurst_14 == pytest.approx(compute_indicators(candles[-33:]).hurst_14)
    _, plus_di, minus_di, di_diff = _wilder_adx(candles, IndicatorConfig().adx_slow)
    assert plus_di > 0 and minus_di >= 0
    assert compute_indicators(_make_candles(80, step=-1.5)).minus_di_20 > 0
    assert (snap.plus_di_20, snap.minus_di_20, snap.di_diff_20) == (plus_di, minus_di, di_diff)
    assert "session_zscore" in as_dict
    assert as_dict["candle_dir"] in (-1.0, 0.0, 1.0)
    assert snap.squeeze in (0.0, 1.0)


def test_compute_indicators_edge_and_short_series():
    with pytest.raises(ValueError, match="vazia"):
        compute_indicators([])

    short = _make_candles(3, step=0.0)
    snap = compute_indicators(short)
    assert snap.macd == 0.0
    assert snap.rsi_14 == 50.0
    assert snap.stoch_k == 50.0
    assert snap.adx_14 == 0.0
    assert snap.bollinger_pct_b == 0.5

    # Serie flat, extremos e ramos de cobertura
    assert _ema_series([], 9) == []
    assert _wilder_atr(short[:1], 14) == 0.0
    assert _wilder_atr(short, 0) == 0.0
    assert _wilder_adx(short, 14) == (0.0, 0.0, 0.0, 0.0)
    # _wilder_adx com len(dxs) <= period
    short_adx = _wilder_adx(_make_candles(14, step=1.0), 10)
    assert short_adx[0] > 0.0
    assert _calc_rsi([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0], 7) == 100.0
    wilder_rsi = _calc_rsi([10.0, 11.0, 12.0, 11.5, 12.5, 13.0, 12.0, 13.5, 14.0, 13.2], 7)
    assert 50.0 < wilder_rsi < 100.0
    assert _calc_rsi([10.0] * 10, 7) == 50.0
    assert _calc_macd([10.0] * 10) == (0.0, 0.0, 0.0, 0.0)
    assert _calc_stochastic(short, 8, 2, 3) == (50.0, 50.0)
    assert _calc_cci_cmo_wr_roc(short, [10.0, 10.0, 10.0]) == (0.0, 0.0, -50.0, 0.0, 0.0)
    assert _calc_bands_and_hurst([10.0] * 5, 10.0, 0.0) == (0.5, 0.0, 0.5, 0.0, 0.5)
    assert _calc_bands_and_hurst([0.0] * 10, 10.0, 0.0)[4] == 0.5
    # Squeeze ativo (baixa variancia dentro de Keltner) e Hurst sobre log-retornos
    _, _, _, sq, hurst_32 = _calc_bands_and_hurst([100.0 + (i % 2) * 0.05 for i in range(40)], 100.0, 2.0)
    assert sq == 1.0 and 0.0 <= hurst_32 <= 1.0
    # Z-score continuo mesmo cruzando 00:00 UTC (sem reset)
    midnight_bars = _make_candles(20, step=0.5, base_epoch=1_764_025_800)
    assert compute_indicators(midnight_bars).session_zscore != 0.0
    flat_bars = [
        Candle(
            "R_10",
            10.0,
            10.0,
            10.0,
            10.0,
            datetime.fromtimestamp(1_764_000_000 + i * 300, tz=UTC),
            1_764_000_000 + i * 300,
        )
        for i in range(25)
    ]
    assert _wilder_adx(flat_bars, 10) == (0.0, 0.0, 0.0, 0.0)
    assert compute_indicators(flat_bars).streak == 0
    decay_bars = [
        Candle("R_10", 10.0, 11.0, 10.0, 10.5, datetime.fromtimestamp(1_764_000_000, tz=UTC), 1_764_000_000),
        Candle("R_10", 10.5, 11.5, 10.5, 11.0, datetime.fromtimestamp(1_764_000_300, tz=UTC), 1_764_000_300),
        Candle("R_10", 11.0, 11.0, 11.0, 11.0, datetime.fromtimestamp(1_764_000_600, tz=UTC), 1_764_000_600),
    ]
    assert _wilder_adx(decay_bars, 1) == (0.0, 0.0, 0.0, 0.0)


def test_indicator_config_ssot_parity_with_settings_json():
    """Garante paridade entre defaults de IndicatorConfig e config/settings.json."""
    from src.domain.indicators.indicator_config import IndicatorConfig, resolve_indicator_config
    from src.shared.settings_io import load_settings_json

    settings = load_settings_json()
    assert resolve_indicator_config(settings) == IndicatorConfig()
    single = compute_indicators(_make_candles(1, step=0.0))
    assert single.session_zscore == 0.0
    assert -1.0 <= single.clv <= 1.0
    assert single.efficiency_ratio == 0.0
