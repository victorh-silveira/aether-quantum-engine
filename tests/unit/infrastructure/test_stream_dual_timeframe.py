from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.models.market_data import Candle
from src.infrastructure.handlers.stream_candle_apply import apply_candle_update, candle_from_ohlc
from src.infrastructure.handlers.stream_handler import StreamHandler
from src.infrastructure.handlers.stream_timeframe import (
    ohlc_payload_granularity,
    resolve_dual_granularity,
    resolve_micro_fetch_count,
    subscribe_candle_streams,
    subscribe_tick_streams,
)


@pytest.fixture
def stream_handler():
    mock_ws = MagicMock()
    mock_ws.send = AsyncMock(return_value={"candles": []})
    return StreamHandler(mock_ws, ["R_10"], {"granularity": 900, "micro_granularity": 300})


def test_resolve_dual_granularity_defaults():
    macro, micro = resolve_dual_granularity({"granularity": 900, "micro_granularity": 300})
    assert macro == 900
    assert micro == 300


def test_resolve_dual_granularity_falls_back_to_m3_micro():
    macro, micro = resolve_dual_granularity({"granularity": 60})
    assert macro == 60
    assert micro == 180


def test_resolve_micro_fetch_count():
    assert resolve_micro_fetch_count({"micro_fetch_count": 128}) == 128
    assert resolve_micro_fetch_count({"micro_history_bars": 256}) == 256


def test_ohlc_payload_granularity_explicit():
    assert ohlc_payload_granularity({"open_time": 1000, "granularity": 900}, 900, 300) == 900


def test_ohlc_payload_granularity_infers_macro_from_epoch():
    assert ohlc_payload_granularity({"open_time": 1800}, 900, 300) == 900


def test_ohlc_payload_granularity_infers_micro_from_epoch():
    assert ohlc_payload_granularity({"open_time": 300}, 900, 300) == 300


def test_candle_from_ohlc_and_apply_update():
    candle = candle_from_ohlc("R_10", {"open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1, "open_time": 900})
    store: dict[str, list] = {"R_10": []}
    last: dict[str, int | None] = {"R_10": None}
    result = apply_candle_update(store, last, "R_10", candle, limit=5)
    assert result.event == "append"
    assert len(store["R_10"]) == 1
    last.clear()
    next_candle = candle_from_ohlc("R_10", {"open": 1.1, "high": 1.2, "low": 0.9, "close": 1.0, "open_time": 1800})
    closed = apply_candle_update(store, last, "R_10", next_candle, limit=5)
    assert closed.closed_epoch == candle.epoch


@pytest.mark.asyncio
async def test_stream_handler_on_macro_candle(stream_handler):
    await stream_handler._on_candle(
        {
            "ohlc": {
                "symbol": "R_10",
                "open": 1.4,
                "high": 1.5,
                "low": 1.3,
                "close": 1.45,
                "open_time": 900,
                "granularity": 900,
            }
        }
    )
    assert stream_handler.macro_candles["R_10"][-1].close == 1.45


@pytest.mark.asyncio
async def test_stream_handler_on_micro_candle_invokes_callback(stream_handler):
    callback = AsyncMock()
    stream_handler.candle_callback = callback
    await stream_handler._on_candle(
        {
            "ohlc": {
                "symbol": "R_10",
                "open": 1.0,
                "high": 1.1,
                "low": 0.9,
                "close": 1.05,
                "open_time": 300,
                "granularity": 300,
            }
        }
    )
    callback.assert_awaited_once()
    assert stream_handler.micro_candles["R_10"][-1].close == 1.05


@pytest.mark.asyncio
async def test_stream_handler_micro_candle_ignores_unknown_symbol(stream_handler):
    await stream_handler._on_candle(
        {
            "ohlc": {
                "symbol": "UNKNOWN",
                "open": 1.0,
                "high": 1.1,
                "low": 0.9,
                "close": 1.0,
                "open_time": 300,
                "granularity": 300,
            }
        }
    )
    assert stream_handler.micro_candles["R_10"] == []


@pytest.mark.asyncio
async def test_stream_handler_macro_candle_ignores_unknown_symbol(stream_handler):
    await stream_handler._on_candle(
        {
            "ohlc": {
                "symbol": "UNKNOWN",
                "open": 1.0,
                "high": 1.1,
                "low": 0.9,
                "close": 1.0,
                "open_time": 900,
                "granularity": 900,
            }
        }
    )
    assert stream_handler.macro_candles["R_10"] == []


def test_stream_handler_get_micro_numpy(stream_handler):
    stream_handler.micro_candles["R_10"] = [Candle("R_10", 1.0, 1.1, 0.9, 1.05, datetime.now(), 60)]
    series = stream_handler.get_micro_numpy_series("R_10")
    assert series.tolist() == [1.05]


def test_get_last_micro_candle_epoch(stream_handler):
    stream_handler.micro_candles["R_10"] = [Candle("R_10", 1.0, 1.1, 0.9, 1.05, datetime.now(), 120)]
    assert stream_handler.get_last_micro_candle_epoch("R_10") == 120


@pytest.mark.asyncio
async def test_stream_handler_macro_buffer_limit():
    ws = MagicMock()
    ws.send = AsyncMock(return_value={"candles": []})
    sh = StreamHandler(ws, ["R_10"], {"buffer_limit": 2, "granularity": 900, "micro_granularity": 300})
    await sh.start_candle_stream(AsyncMock())
    payload = {
        "symbol": "R_10",
        "open": 1.0,
        "high": 1.1,
        "low": 0.9,
        "close": 1.0,
        "granularity": 900,
    }
    await sh._on_candle({"ohlc": {**payload, "open_time": 900}})
    await sh._on_candle({"ohlc": {**payload, "open_time": 900, "close": 1.05}})
    await sh._on_candle({"ohlc": {**payload, "open_time": 1800, "close": 1.1}})
    await sh._on_candle({"ohlc": {**payload, "open_time": 2700, "close": 1.2}})
    assert len(sh.macro_candles["R_10"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("granularity", [300, 900])
async def test_late_ohlc_does_not_move_buffer_backwards(stream_handler, granularity):
    """Uma mensagem da vela anterior não fecha a vela atual."""
    stream_handler.candle_callback = AsyncMock()
    candle = {"symbol": "R_10", "open": 1.0, "high": 1.2, "low": 0.9, "close": 1.1, "granularity": granularity}
    await stream_handler._on_candle({"ohlc": dict(candle, open_time=granularity * 2)})
    stream_handler.candle_callback.reset_mock()
    await stream_handler._on_candle({"ohlc": dict(candle, open_time=granularity)})
    buffer = stream_handler.micro_candles if granularity == 300 else stream_handler.macro_candles
    assert [bar.epoch for bar in buffer["R_10"]] == [granularity * 2]
    stream_handler.candle_callback.assert_not_awaited()


@pytest.mark.asyncio
async def test_market_subscription_refuses_broker_rejection():
    """Um erro retornado pelo broker invalida a sincronização nova."""
    ws = MagicMock(send=AsyncMock(return_value={"error": {"code": "Unavailable"}}))
    with pytest.raises(ConnectionError, match="rejeitou inscricao"):
        await subscribe_candle_streams(ws, ["R_10"], 300)
    with pytest.raises(ConnectionError, match="rejeitou inscricao"):
        await subscribe_tick_streams(ws, ["R_10"])
