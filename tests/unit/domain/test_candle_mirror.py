"""Testes unitarios de espelhamento de velas e combinacao simetrica de polaridade."""

from __future__ import annotations

from datetime import UTC, datetime

from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.domain.services.candle_mirror import combine_polarity_probs, mirror_candles


def test_mirror_candles_inverte_precos_e_extremos():
    """Espelha abertura, fechamento, maxima e minima em torno da abertura inicial."""
    assert mirror_candles([]) == []
    ts0 = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    ts1 = datetime(2026, 12, 28, 12, 1, tzinfo=UTC)
    candles = [
        Candle("R_10", 100.0, 102.0, 99.0, 101.0, ts0, 1000),
        Candle("R_10", 101.0, 104.0, 100.5, 103.0, ts1, 1060),
    ]
    mirrored = mirror_candles(candles)
    assert (mirrored[0].open, mirrored[0].high, mirrored[0].low, mirrored[0].close) == (100.0, 101.0, 98.0, 99.0)
    assert (mirrored[1].open, mirrored[1].high, mirrored[1].low, mirrored[1].close) == (99.0, 99.5, 96.0, 97.0)


def test_combine_polarity_probs_neutraliza_vies_e_desempata():
    """Neutraliza vies intrinseco em serie simetrica e resolve empates deterministicamente."""
    direction, p_call, p_put, conf = combine_polarity_probs(
        0.5577, 0.4423, 0.56, 0.5577, 0.4423, 0.56, ema_mid=100.0, ema_slow=99.0
    )
    assert direction is TradeDirection.CALL
    assert p_call == 0.5 and p_put == 0.5 and conf == 0.56

    direction_put, p_call2, p_put2, _ = combine_polarity_probs(
        0.55, 0.45, 0.55, 0.55, 0.45, 0.55, ema_mid=98.0, ema_slow=99.0
    )
    assert direction_put is TradeDirection.PUT
    assert p_call2 == 0.5 and p_put2 == 0.5

    direction_real, p_call3, p_put3, _ = combine_polarity_probs(0.62, 0.38, 0.62, 0.44, 0.56, 0.56)
    assert direction_real is TradeDirection.CALL
    assert round(p_call3, 4) == 0.59 and round(p_put3, 4) == 0.41

    direction_zero, z_call, z_put, _ = combine_polarity_probs(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ema_mid=10.0, ema_slow=5.0)
    assert direction_zero is TradeDirection.CALL and z_call == 0.0 and z_put == 0.0
