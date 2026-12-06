import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import websockets

from src.infrastructure.api.websocket_manager import WebSocketManager


@pytest.fixture
def ws_manager():
    return WebSocketManager("ws://test", request_timeout=1, ping_interval=0.1)


@pytest.mark.asyncio
async def test_ws_connect_requires_uri():
    mgr = WebSocketManager("")
    with pytest.raises(ConnectionError):
        await mgr.connect()


@pytest.mark.asyncio
async def test_ws_connect_retries_then_raises():
    mgr = WebSocketManager("wss://api.derivws.com/ws/demo?otp=x")
    with patch(
        "src.infrastructure.api.websocket_manager.connect_wss_with_ip_failover",
        new_callable=AsyncMock,
    ) as mock_connect:
        mock_connect.side_effect = TimeoutError("timed out during opening handshake")
        with pytest.raises(ConnectionError, match="esgotada"):
            await mgr.connect(max_attempts=3, retry_delay=0.01, open_timeout=1.0)
    assert mock_connect.await_count == 3
    assert mgr.is_running is False


@pytest.mark.asyncio
async def test_ws_connect_sets_uri_argument():
    mgr = WebSocketManager("")
    with patch(
        "src.infrastructure.api.websocket_manager.connect_wss_with_ip_failover",
        new_callable=AsyncMock,
    ) as mock_connect:
        mock_connect.return_value = AsyncMock()
        await mgr.connect(uri="wss://api.derivws.com/ws/demo?otp=x")
    assert mgr.uri == "wss://api.derivws.com/ws/demo?otp=x"


@pytest.mark.asyncio
async def test_ws_connect_rejects_http_401_otp():
    mgr = WebSocketManager("wss://stale?otp=old")
    response = MagicMock()
    response.status_code = 401
    status_exc = websockets.InvalidStatus(response)
    with (
        patch(
            "src.infrastructure.api.websocket_manager.connect_wss_with_ip_failover",
            new_callable=AsyncMock,
            side_effect=status_exc,
        ),
        pytest.raises(ConnectionError, match="401"),
    ):
        await mgr.connect(max_attempts=1)
    assert mgr.uri == ""


@pytest.mark.asyncio
async def test_ws_connect_401_refreshes_otp_via_uri_factory():
    mgr = WebSocketManager("wss://stale?otp=old")
    response = MagicMock()
    response.status_code = 401
    status_exc = websockets.InvalidStatus(response)
    fresh = AsyncMock()
    factory = AsyncMock(return_value="wss://fresh?otp=new")
    with patch(
        "src.infrastructure.api.websocket_manager.connect_wss_with_ip_failover",
        new_callable=AsyncMock,
        side_effect=[status_exc, fresh],
    ) as mock_connect:
        await mgr.connect(max_attempts=2, retry_delay=0.01, uri_factory=factory)
    assert mgr.is_running is True
    assert mgr.uri == "wss://fresh?otp=new"
    assert mock_connect.await_count == 2
    factory.assert_awaited()


@pytest.mark.asyncio
async def test_ws_connect_retries_on_non_401_invalid_status():
    mgr = WebSocketManager("wss://api.derivws.com/ws/demo?otp=x")
    response = MagicMock()
    response.status_code = 503
    status_exc = websockets.InvalidStatus(response)
    with (
        patch(
            "src.infrastructure.api.websocket_manager.connect_wss_with_ip_failover",
            new_callable=AsyncMock,
            side_effect=status_exc,
        ) as mock_connect,
        pytest.raises(ConnectionError, match="esgotada"),
    ):
        await mgr.connect(max_attempts=2, retry_delay=0.01)
    assert mock_connect.await_count == 2
    assert mgr.uri == "wss://api.derivws.com/ws/demo?otp=x"


@pytest.mark.asyncio
async def test_ws_connect_and_close(ws_manager):
    with patch("websockets.connect", new_callable=AsyncMock) as mock_connect:
        mock_connect.return_value = AsyncMock()
        await ws_manager.connect()
        assert ws_manager.is_running is True
        await ws_manager.close()
        assert ws_manager.is_running is False


@pytest.mark.asyncio
async def test_ws_send_receive_flow(ws_manager):
    ws_manager.ws = AsyncMock()
    ws_manager.is_running = True

    async def respond(payload):
        req_id = json.loads(payload)["req_id"]
        ws_manager.callbacks[req_id].set_result({"req_id": req_id, "msg": "ok"})

    ws_manager.ws.send.side_effect = respond
    request = {"cmd": "test"}
    assert (await ws_manager.send(request))["msg"] == "ok"
    assert request == {"cmd": "test"}
    assert not ws_manager.callbacks


@pytest.mark.asyncio
async def test_ws_timeout_preserves_other_request_and_close_fails_it(ws_manager):
    ws_manager.ws = AsyncMock()
    ws_manager.is_running = True
    first = asyncio.create_task(ws_manager.send({"time": 1}, timeout=0.01))
    second = asyncio.create_task(ws_manager.send({"portfolio": 1}, timeout=5))

    with pytest.raises(TimeoutError):
        await first
    assert set(ws_manager.callbacks) == {2}
    await ws_manager.close()
    with pytest.raises(ConnectionError):
        await second
    assert not ws_manager.callbacks


def test_ws_local_request_limits_are_independent(ws_manager):
    for _ in range(30):
        ws_manager._admit_request("profit_table", 1)
    with pytest.raises(RuntimeError, match="limite local"):
        ws_manager._admit_request("portfolio", 1)
    ws_manager._admit_request("proposal", 1)
    ws_manager._admit_request("statement", 61)


@pytest.mark.asyncio
async def test_ws_send_errors(ws_manager):
    ws_manager.ws = None
    before = ws_manager.req_id_counter
    with pytest.raises(ConnectionError):
        await ws_manager.send({"cmd": "test"})
    assert ws_manager.req_id_counter == before
    assert ws_manager.callbacks == {}

    ws_manager.ws = AsyncMock()
    ws_manager.is_running = True
    with pytest.raises(asyncio.TimeoutError):
        await ws_manager.send({"cmd": "timeout"}, timeout=0.01)


async def _stream_messages(*messages):
    for message in messages:
        yield message
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_saturated_stream_marks_connection_offline(ws_manager):
    ws_manager.ws = AsyncMock()
    ws_manager.ws.__aiter__.side_effect = lambda: _stream_messages(*(['{"msg_type":"tick"}'] * 65))
    ws_manager.is_running = True
    ws_manager.subscribe("tick", AsyncMock())
    await ws_manager._listen()
    assert not ws_manager.is_running


@pytest.mark.asyncio
async def test_only_current_subscription_or_pending_request_reaches_callback(ws_manager):
    ws_manager.ws = AsyncMock()
    ws_manager.callbacks[1] = asyncio.get_running_loop().create_future()
    callback = AsyncMock()
    ws_manager.subscribe("tick", callback)
    frames = [
        {"req_id": 1, "subscription": {"id": "new"}},
        {"req_id": 1, "subscription": {"id": "old"}},
        {"req_id": 9},
        {"req_id": 1, "subscription": {"id": "new"}},
    ]
    ws_manager.ws.__aiter__.side_effect = lambda: _stream_messages(
        *(json.dumps({"msg_type": "tick", **frame}) for frame in frames)
    )
    await ws_manager._listen()
    assert callback.await_count == 2


@pytest.mark.asyncio
async def test_ws_listen_logic(ws_manager):
    ws_manager.ws = AsyncMock()
    data = json.dumps({"req_id": 1, "msg_type": "tick", "tick": {"q": 1}})
    ws_manager.ws.__aiter__.side_effect = lambda: _stream_messages(data)

    mock_cb = AsyncMock()
    ws_manager.subscribe("tick", mock_cb)

    future = asyncio.get_event_loop().create_future()
    ws_manager.callbacks[1] = future

    task = asyncio.create_task(ws_manager._listen())
    await asyncio.sleep(0.05)
    ws_manager.is_running = False
    await task

    assert mock_cb.called
    assert future.done()
    assert (await future)["req_id"] == 1


@pytest.mark.asyncio
async def test_ws_listen_exceptions(ws_manager):
    ws_manager.ws = AsyncMock()
    ws_manager.ws.__aiter__.side_effect = websockets.ConnectionClosed(None, None)
    ws_manager.is_running = True
    await ws_manager._listen()
    assert ws_manager.is_running is False

    ws_manager.ws.__aiter__.side_effect = Exception("error")
    ws_manager.is_running = True
    await ws_manager._listen()
    assert ws_manager.is_running is False


@pytest.mark.asyncio
async def test_ws_ping_loop(ws_manager):
    ws_manager.ws = AsyncMock()
    ws_manager.is_running = True

    async def stop_after_delay():
        await asyncio.sleep(0.15)
        ws_manager.is_running = False

    await asyncio.gather(ws_manager._ping_loop(), stop_after_delay())
    assert ws_manager.ws.send.called


@pytest.mark.asyncio
async def test_ws_ping_loop_exception(ws_manager):
    ws_manager.ws = AsyncMock()
    ws_manager.ws.send.side_effect = Exception("ping_fail")
    ws_manager.is_running = True
    await ws_manager._ping_loop()
    assert ws_manager.ws.send.called
    assert ws_manager.is_running is False
    assert ws_manager.ws.close.called


@pytest.mark.asyncio
async def test_ws_ping_loop_critical_fail(ws_manager):
    ws_manager.ws = AsyncMock()
    ws_manager.is_running = True

    with (
        patch("asyncio.sleep", side_effect=Exception("critical_fail")),
        patch.object(ws_manager.logger, "error") as mock_log,
    ):
        await ws_manager._ping_loop()
        assert mock_log.called
        assert ws_manager.is_running is False


@pytest.mark.asyncio
async def test_ws_heuristic_routing(ws_manager):
    ws_manager.ws = AsyncMock()
    data_ohlc = json.dumps({"ohlc": {"symbol": "R_10"}})
    data_poc = json.dumps({"proposal_open_contract": {"id": 1}})

    ws_manager.ws.__aiter__.side_effect = lambda: _stream_messages(data_ohlc, data_poc)

    cb_ohlc = AsyncMock()
    cb_poc = AsyncMock()
    ws_manager.subscribe("ohlc", cb_ohlc)
    ws_manager.subscribe("proposal_open_contract", cb_poc)

    task = asyncio.create_task(ws_manager._listen())
    await asyncio.sleep(0.1)
    ws_manager.is_running = False
    await task

    assert cb_ohlc.called
    assert cb_poc.called


@pytest.mark.asyncio
async def test_ws_callback_error_handling(ws_manager):
    ws_manager.ws = AsyncMock()
    data = json.dumps({"msg_type": "fail", "data": "test"})
    ws_manager.ws.__aiter__.side_effect = lambda: _stream_messages(data)

    async def failing_cb(d):
        raise Exception("Callback Fail")

    ws_manager.subscribe("fail", failing_cb)

    with patch.object(ws_manager.logger, "error") as mock_log:
        task = asyncio.create_task(ws_manager._listen())
        await asyncio.sleep(0.1)
        ws_manager.is_running = False
        await task
        assert mock_log.called


@pytest.mark.asyncio
async def test_ws_connect_single_flight(ws_manager):
    ws_manager._connect_in_progress = True
    ws_manager.uri = ""
    await ws_manager.connect()
    assert ws_manager._connect_in_progress is True


@pytest.mark.asyncio
async def test_clean_1001_ends_listener_and_marks_socket_offline(ws_manager):
    """O iterador WebSocket pode encerrar normalmente com código 1001."""
    ws_manager.ws = MagicMock()
    ws_manager.ws.__aiter__.return_value = []
    ws_manager.ws.close_code = 1001
    ws_manager.ws.close_reason = "connection lifetime exceeded"
    ws_manager.is_running = True
    await ws_manager._listen()
    assert ws_manager.is_running is False


@pytest.mark.asyncio
async def test_old_listener_cannot_affect_new_socket(ws_manager):
    original = MagicMock(close_code=1001, close_reason="expired")
    replacement = MagicMock()
    ws_manager.ws = original
    ws_manager.is_running = True

    async def messages():
        yield "[]"
        ws_manager.ws = replacement
        yield '{"req_id":1}'

    original.__aiter__.side_effect = messages
    await ws_manager._listen()
    assert ws_manager.is_running
    assert ws_manager.ws is replacement
