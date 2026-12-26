"""Testes baseados em propriedades para garantir causalidade estrita dos indicadores."""

from hypothesis import (
    given,
    settings,
    strategies as st,
)

from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.market_data import Candle


def _build_candles(closes: list[float]) -> list[Candle]:
    """Constroi lista deterministica de velas M1 sinteticas."""
    candles: list[Candle] = []
    for idx, close in enumerate(closes):
        prev = closes[idx - 1] if idx > 0 else close
        high = max(prev, close) + 0.1
        low = min(prev, close) - 0.1
        candles.append(
            Candle(
                symbol="R_10",
                epoch=1700000000 + idx * 60,
                time=1700000000 + idx * 60,
                open=prev,
                high=high,
                low=low,
                close=close,
            )
        )
    return candles


@settings(max_examples=25, deadline=None)
@given(
    base_closes=st.lists(
        st.floats(min_value=100.0, max_value=200.0, allow_nan=False, allow_infinity=False), min_size=60, max_size=65
    ),
    future_a=st.floats(min_value=50.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    future_b=st.floats(min_value=50.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_compute_indicators_is_strictly_causal(base_closes: list[float], future_a: float, future_b: float):
    """Alterar velas futuras nao altera o snapshot calculado no prefixo passado."""
    prefix = _build_candles(base_closes)
    snap_prefix = compute_indicators(prefix)
    snap_a = compute_indicators(_build_candles([*base_closes, future_a])[:-1])
    snap_b = compute_indicators(_build_candles([*base_closes, future_b])[:-1])
    assert snap_prefix == snap_a == snap_b
