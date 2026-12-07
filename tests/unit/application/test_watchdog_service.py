import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.error import HTTPError

import pytest

from src.application.services.orchestrator.watchdog_service import (
    AetherWatchdog,
    WatchdogState,
    build_watchdog,
    start_ingestion_watchdog,
    stop_ingestion_watchdog,
    stream_reconnect,
)


@pytest.mark.asyncio
async def test_incident_log_is_rate_limited_per_channel(monkeypatch, caplog):
    watchdog = AetherWatchdog(MagicMock())
    loop = asyncio.get_running_loop()
    now = loop.time()
    with caplog.at_level("INFO", logger="AETH"):
        monkeypatch.setattr(loop, "time", lambda: now)
        watchdog._log_incident("market", "canal desconectado", "offline")
        watchdog._log_incident("market", "canal desconectado", "HTTP 503")
        watchdog._log_incident("broker", "canal desconectado", "offline")
        now += 60
        watchdog._log_incident("market", "canal desconectado", "HTTP 504")
        watchdog._log_restored("market")
        watchdog._log_incident("market", "canal desconectado", "offline")
    assert caplog.text.count("canal=market") == 4
    assert caplog.text.count("canal=broker") == 1
    assert "tentativas=2 | ultimo_erro=HTTP 504" in caplog.text


@pytest.mark.asyncio
async def test_broker_reconnect_retries_without_resetting_market(monkeypatch):
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = False
    orch.market_ws = SimpleNamespace(is_running=True)
    orch.stream.is_synchronized = True
    orch.stream.tick_buffer.last_tick_monotonic.return_value = asyncio.get_running_loop().time()
    orch.stream.reconnect_stream = AsyncMock()
    rejected = HTTPError("https://example.test/?otp=secret", 401, "Denied", None, None)
    reconnect = AsyncMock(side_effect=[ConnectionError("1001"), rejected, None])
    monkeypatch.setattr("src.application.services.orchestrator.watchdog_service.reconnect_broker", reconnect)
    monkeypatch.setattr("src.application.services.orchestrator.watchdog_service.asyncio.sleep", AsyncMock())
    watchdog = AetherWatchdog(orch)
    await watchdog._evaluate()
    await watchdog._broker_recovery
    assert reconnect.await_count == 3
    orch.stream.reconnect_stream.assert_not_awaited()


@pytest.mark.asyncio
async def test_watchdog_stale_triggers_reconnect():
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = True
    orch.stream.is_synchronized = True
    orch.stream.tick_buffer.last_tick_monotonic = MagicMock(return_value=0.0)
    orch._stream_ready_mono = 0.0
    orch._save_full_state = AsyncMock()
    orch.stream.reconnect_stream = AsyncMock(return_value=True)

    watchdog = AetherWatchdog(orch, stale_seconds=30.0, poll_interval=0.01)
    loop = asyncio.get_running_loop()
    orch.stream.tick_buffer.last_tick_monotonic = MagicMock(return_value=loop.time() - 35.0)

    await watchdog._evaluate()

    assert watchdog.state == WatchdogState.HEALTHY
    orch._save_full_state.assert_awaited_once()
    orch.stream.reconnect_stream.assert_awaited_once_with(orch)


@pytest.mark.asyncio
async def test_failed_market_reconnect_sets_retry_backoff():
    orch = MagicMock()
    orch._save_full_state = AsyncMock()
    orch.stream.reconnect_stream = AsyncMock(return_value=False)
    watchdog = AetherWatchdog(orch)
    await watchdog._recover_stale_stream(0)
    assert watchdog._market_retry_at > watchdog._last_reconnect_mono
    assert watchdog._market_retry_delay == 2


@pytest.mark.asyncio
async def test_watchdog_healthy_when_tick_recent():
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = True
    orch.stream.is_synchronized = True
    loop = asyncio.get_running_loop()
    orch.stream.tick_buffer.last_tick_monotonic = MagicMock(return_value=loop.time() - 2.0)
    orch.stream.reconnect_stream = AsyncMock()

    watchdog = AetherWatchdog(orch, stale_seconds=30.0, poll_interval=0.01)
    await watchdog._evaluate()

    assert watchdog.state == WatchdogState.HEALTHY
    orch.stream.reconnect_stream.assert_not_awaited()


@pytest.mark.asyncio
async def test_start_stop_ingestion_watchdog():
    orch = MagicMock()
    orch.config = {
        "orchestrator": {
            "watchdog_enabled": True,
            "watchdog_stale_tick_seconds": 30,
            "watchdog_poll_interval_seconds": 60,
        }
    }
    orch.running = True
    await start_ingestion_watchdog(orch)
    assert isinstance(orch._ingestion_watchdog, AetherWatchdog)
    await stop_ingestion_watchdog(orch)
    assert orch._ingestion_watchdog is None


def test_build_watchdog_disabled():
    orch = MagicMock()
    orch.config = {"orchestrator": {"watchdog_enabled": False}}
    assert build_watchdog(orch) is None


@pytest.mark.asyncio
async def test_watchdog_start_idempotent():
    orch = MagicMock()
    orch.running = False
    watchdog = AetherWatchdog(orch, stale_seconds=30.0, poll_interval=100.0)
    await watchdog.start()
    first = watchdog._task
    await watchdog.start()
    assert watchdog._task is first
    await watchdog.stop()


@pytest.mark.asyncio
async def test_watchdog_stop_noop_without_task():
    watchdog = AetherWatchdog(MagicMock())
    await watchdog.stop()


@pytest.mark.asyncio
async def test_watchdog_run_loop_cancelled():
    orch = MagicMock()
    orch.running = True
    watchdog = AetherWatchdog(orch, poll_interval=0.001)
    iterations = 0

    async def fake_sleep(_sec: float) -> None:
        nonlocal iterations
        iterations += 1
        if iterations >= 2:
            raise asyncio.CancelledError()

    with (
        patch(
            "src.application.services.orchestrator.watchdog_service.asyncio.sleep",
            side_effect=fake_sleep,
        ),
        patch.object(watchdog, "_evaluate", new_callable=AsyncMock),
        pytest.raises(asyncio.CancelledError),
    ):
        await watchdog._run_loop()


@pytest.mark.asyncio
async def test_watchdog_skips_when_not_running():
    orch = MagicMock()
    orch.running = False
    watchdog = AetherWatchdog(orch)
    await watchdog._evaluate()


@pytest.mark.asyncio
async def test_watchdog_skips_when_stream_unsynced():
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = True
    orch.stream.is_synchronized = False
    watchdog = AetherWatchdog(orch)
    await watchdog._evaluate()


@pytest.mark.asyncio
async def test_watchdog_grace_period_after_stream_ready():
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = True
    orch.stream.is_synchronized = True
    loop = asyncio.get_running_loop()
    orch.stream.tick_buffer.last_tick_monotonic = MagicMock(return_value=0.0)
    orch._stream_ready_mono = loop.time() - 5.0
    orch.stream.reconnect_stream = AsyncMock()
    watchdog = AetherWatchdog(orch, stale_seconds=30.0)
    await watchdog._evaluate()
    orch.stream.reconnect_stream.assert_not_awaited()


@pytest.mark.asyncio
async def test_watchdog_skips_when_no_ready_mono_and_no_ticks():
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = True
    orch.stream.is_synchronized = True
    orch.stream.tick_buffer.last_tick_monotonic = MagicMock(return_value=0.0)
    orch._stream_ready_mono = 0.0
    orch.stream.reconnect_stream = AsyncMock()
    watchdog = AetherWatchdog(orch, stale_seconds=30.0)
    await watchdog._evaluate()
    orch.stream.reconnect_stream.assert_not_awaited()


@pytest.mark.asyncio
async def test_watchdog_clears_stale_when_tick_resumes():
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = True
    orch.stream.is_synchronized = True
    loop = asyncio.get_running_loop()
    orch.stream.tick_buffer.last_tick_monotonic = MagicMock(return_value=loop.time() - 2.0)
    orch.stream.reconnect_stream = AsyncMock()
    watchdog = AetherWatchdog(orch, stale_seconds=30.0)
    watchdog._state = WatchdogState.STALE_DATA
    await watchdog._evaluate()
    assert watchdog.state == WatchdogState.HEALTHY


@pytest.mark.asyncio
async def test_watchdog_skips_recovery_when_lock_held():
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = True
    orch.stream.is_synchronized = True
    loop = asyncio.get_running_loop()
    orch.stream.tick_buffer.last_tick_monotonic = MagicMock(return_value=loop.time() - 40.0)
    orch._save_full_state = AsyncMock()
    orch.stream.reconnect_stream = AsyncMock(return_value=True)
    watchdog = AetherWatchdog(orch, stale_seconds=30.0)
    async with watchdog._recovering:
        await watchdog._evaluate()
    orch.stream.reconnect_stream.assert_not_awaited()


@pytest.mark.asyncio
async def test_watchdog_recovers_when_save_state_fails():
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = True
    orch.stream.is_synchronized = True
    loop = asyncio.get_running_loop()
    orch.stream.tick_buffer.last_tick_monotonic = MagicMock(return_value=loop.time() - 40.0)
    orch._stream_ready_mono = 0.0
    orch._save_full_state = AsyncMock(side_effect=RuntimeError("persist fail"))
    orch.stream.reconnect_stream = AsyncMock(return_value=True)
    watchdog = AetherWatchdog(orch, stale_seconds=30.0)
    await watchdog._evaluate()
    orch.stream.reconnect_stream.assert_awaited_once()


@pytest.mark.asyncio
async def test_stream_reconnect_helpers():
    assert await stream_reconnect(MagicMock(stream=None)) is False
    orch = MagicMock()
    orch.stream = MagicMock(spec=[])
    assert await stream_reconnect(orch) is False


@pytest.mark.asyncio
async def test_watchdog_reconnect_cooldown_skips_repeat():
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = True
    orch.stream.is_synchronized = True
    loop = asyncio.get_running_loop()
    orch.stream.tick_buffer.last_tick_monotonic = MagicMock(return_value=loop.time() - 100.0)
    orch._stream_ready_mono = 0.0
    orch._save_full_state = AsyncMock()
    orch.stream.reconnect_stream = AsyncMock(return_value=True)
    watchdog = AetherWatchdog(orch, stale_seconds=30.0, reconnect_cooldown_seconds=90.0)
    await watchdog._evaluate()
    orch.stream.reconnect_stream.assert_awaited_once()
    orch.stream.reconnect_stream.reset_mock()
    await watchdog._evaluate()
    orch.stream.reconnect_stream.assert_not_awaited()
    assert watchdog.state == WatchdogState.STALE_DATA


@pytest.mark.asyncio
async def test_watchdog_recover_stale_stream_cooldown_early_return():
    orch = MagicMock()
    orch._save_full_state = AsyncMock()
    orch.stream.reconnect_stream = AsyncMock(return_value=True)
    watchdog = AetherWatchdog(orch, stale_seconds=30.0, reconnect_cooldown_seconds=90.0)
    loop = asyncio.get_running_loop()
    watchdog._last_reconnect_mono = loop.time()
    await watchdog._recover_stale_stream(100.0)
    orch.stream.reconnect_stream.assert_not_awaited()


@pytest.mark.asyncio
async def test_start_ingestion_watchdog_disabled():
    orch = MagicMock()
    orch.config = {"orchestrator": {"watchdog_enabled": False}}
    await start_ingestion_watchdog(orch)
    assert orch._ingestion_watchdog is None


@pytest.mark.asyncio
@pytest.mark.parametrize("has_callback", [True, False])
async def test_disconnected_socket_reconnects_after_startup(has_callback):
    """Um socket fechado é recuperado sem esperar por ticks de uma sessão encerrada."""
    orch = MagicMock()
    orch.running = True
    orch.ws.is_running = False
    orch.stream.candle_callback = AsyncMock() if has_callback else None
    orch.stream.reconnect_stream = AsyncMock(return_value=True)
    orch._save_full_state = AsyncMock()
    await AetherWatchdog(orch)._evaluate()
    assert orch.stream.reconnect_stream.await_count == int(has_callback)


@pytest.mark.asyncio
async def test_watchdog_waits_for_stream_initialization():
    """O watchdog aguarda o handler durante a inicialização."""
    orch = MagicMock(running=True, stream=None)
    await AetherWatchdog(orch)._evaluate()
    orch._save_full_state.assert_not_called()
