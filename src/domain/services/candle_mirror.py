"""Espelhamento vertical de velas e combinacao simetrica de polaridade."""

from __future__ import annotations

from dataclasses import replace

from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection


def mirror_candles(candles: list[Candle]) -> list[Candle]:
    """Espelha verticalmente as velas em torno da abertura inicial, invertendo high e low."""
    if not candles:
        return []
    base = candles[0].open
    return [
        replace(
            candle,
            open=2.0 * base - candle.open,
            high=2.0 * base - candle.low,
            low=2.0 * base - candle.high,
            close=2.0 * base - candle.close,
        )
        for candle in candles
    ]


def combine_polarity_probs(
    p_call_orig: float,
    p_put_orig: float,
    conf_orig: float,
    p_call_mirr: float,
    p_put_mirr: float,
    conf_mirr: float,
    *,
    ema_mid: float = 0.0,
    ema_slow: float = 0.0,
) -> tuple[TradeDirection, float, float, float]:
    """Neutraliza vies intrinseco combinando a serie original com a serie espelhada."""
    p_call = 0.5 * (p_call_orig + p_put_mirr)
    p_put = 0.5 * (p_put_orig + p_call_mirr)
    total = p_call + p_put
    if total > 1e-12:
        p_call /= total
        p_put /= total
    conf = 0.5 * (conf_orig + conf_mirr)
    if p_call == p_put:
        direction = TradeDirection.CALL if ema_mid >= ema_slow else TradeDirection.PUT
    else:
        direction = TradeDirection.CALL if p_call > p_put else TradeDirection.PUT
    return direction, p_call, p_put, conf
