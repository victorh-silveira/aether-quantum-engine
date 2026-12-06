"""Watchdog de ingestao: detecta inanicao de ticks e reconecta o stream."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
from enum import StrEnum
from typing import Any

from src.application.services.orchestrator.engine_supervisor import spawn_background
from src.application.services.orchestrator.ws_bootstrap import reconnect_broker


logger = logging.getLogger("AETH")


class WatchdogState(StrEnum):
    """Estado de saude da ingestao de mercado."""

    HEALTHY = "HEALTHY"
    STALE_DATA = "STALE_DATA"


def _watchdog_cfg(orch: Any) -> dict[str, Any]:
    """Extrai bloco orchestrator da configuracao do motor."""
    chunk = orch.config.get("orchestrator") if isinstance(orch.config, dict) else {}
    return chunk if isinstance(chunk, dict) else {}


def watchdog_enabled(orch: Any) -> bool:
    """Indica se o watchdog de ingestao esta habilitado."""
    return bool(_watchdog_cfg(orch).get("watchdog_enabled", True))


class AetherWatchdog:
    """Monitora TickBuffer e forca reconnect do stream em inanicao de fluxo."""

    def __init__(
        self,
        orch: Any,
        *,
        stale_seconds: float = 30.0,
        poll_interval: float = 5.0,
        reconnect_cooldown_seconds: float = 60.0,
    ) -> None:
        self._orch = orch
        self._stale_seconds = max(5.0, float(stale_seconds))
        self._poll_interval = max(1.0, float(poll_interval))
        self._reconnect_cooldown = max(0.0, float(reconnect_cooldown_seconds))
        self._state = WatchdogState.HEALTHY
        self._task: asyncio.Task[None] | None = None
        self._recovering = asyncio.Lock()
        self._last_reconnect_mono = 0.0
        self._broker_recovery = None
        self._market_retry_at = 0.0
        self._market_retry_delay = 1.0
        self._incidents: dict[str, tuple[float, int]] = {}

    @property
    def state(self) -> WatchdogState:
        """Estado atual do watchdog."""
        return self._state

    async def start(self) -> None:
        """Inicia loop de monitoramento em background."""
        if self._task is not None and not self._task.done():
            return
        self._task = spawn_background(self._orch, self._run_loop(), name="aether-watchdog")

    async def stop(self) -> None:
        """Cancela task de monitoramento."""
        task = self._task
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        self._task = None

    async def _run_loop(self) -> None:
        """Loop perpetuo de verificacao de atividade de ticks."""
        try:
            while getattr(self._orch, "running", False):
                await asyncio.sleep(self._poll_interval)
                await self._evaluate()
        except asyncio.CancelledError:
            raise

    async def _evaluate(self) -> None:
        """Avalia idade do ultimo tick e dispara recuperacao se necessario."""
        orch = self._orch
        if not getattr(orch, "running", False):
            return
        stream = getattr(orch, "stream", None)
        if stream is None:
            return
        market = vars(orch).get("market_ws", orch.ws)
        if (
            market is not orch.ws
            and not orch.ws.is_running
            and (self._broker_recovery is None or self._broker_recovery.done())
        ):
            self._broker_recovery = spawn_background(orch, self._recover_broker(), name="deriv-broker-recovery")
        if not market.is_running:
            if (
                stream.candle_callback is not None
                and not self._recovering.locked()
                and asyncio.get_running_loop().time() >= self._market_retry_at
            ):
                await self._recover_stale_stream(0.0)
            return
        if not stream.is_synchronized:
            return
        buffer = stream.tick_buffer
        now = asyncio.get_running_loop().time()
        last_tick = buffer.last_tick_monotonic()
        if last_tick <= 0.0:
            ready_mono = float(getattr(orch, "_stream_ready_mono", 0.0))
            if ready_mono > 0.0 and (now - ready_mono) < self._stale_seconds:
                return
            if ready_mono <= 0.0:
                return
        elif (now - last_tick) <= self._stale_seconds:
            if self._state == WatchdogState.STALE_DATA:
                self._state = WatchdogState.HEALTHY
            return
        if self._recovering.locked():
            return
        if (
            self._reconnect_cooldown > 0.0
            and self._last_reconnect_mono > 0.0
            and (now - self._last_reconnect_mono) < self._reconnect_cooldown
        ):
            self._state = WatchdogState.STALE_DATA
            return
        self._state = WatchdogState.STALE_DATA
        await self._recover_stale_stream(now - max(last_tick, 0.0))

    async def _recover_broker(self) -> None:
        """Restaura o broker em paralelo ao watchdog de mercado."""
        orch = self._orch
        delay = 1.0
        while orch.running and not orch.ws.is_running:
            self._log_incident(
                "broker",
                "canal desconectado",
                vars(orch).get("_broker_reconnect_error", vars(orch.ws).get("last_disconnect", "offline")),
            )
            try:
                await reconnect_broker(orch)
                self._log_restored("broker")
                return
            except Exception as exc:
                error = exc.__cause__ or exc
                status = getattr(error, "code", None) or getattr(getattr(error, "response", None), "status_code", None)
                detail = f"HTTP {status}" if isinstance(status, int) else type(exc).__name__
                if status in (401, 403) and vars(orch).get("_broker_reconnect_error") != detail:
                    logger.warning("DERIV | canal=broker | falha de autenticação | %s", detail)
                orch._broker_reconnect_error = detail
                logger.debug("AUTH: reconexao Deriv falhou (%s)", detail)
                await asyncio.sleep(random.SystemRandom().uniform(delay / 2, delay))
                delay = min(30.0, delay * 2)

    async def _recover_stale_stream(self, stale_age: float) -> None:
        """Salva risco e reconecta WebSocket sem encerrar o motor."""
        async with self._recovering:
            orch = self._orch
            now = asyncio.get_running_loop().time()
            if (
                stale_age > 0.0
                and self._reconnect_cooldown > 0.0
                and self._last_reconnect_mono > 0.0
                and (now - self._last_reconnect_mono) < self._reconnect_cooldown
            ):
                return
            self._log_incident(
                "market",
                f"STALE_DATA | ultimo tick ha {stale_age:.2f}s" if stale_age > 0 else "canal desconectado",
                vars(orch).get(
                    "_market_reconnect_error",
                    vars(vars(orch).get("market_ws", orch.ws)).get("last_disconnect", "offline"),
                ),
            )
            try:
                await orch._save_full_state()
            except Exception as exc:
                logger.warning("WATCHDOG: falha ao salvar snapshot antes do reconnect: %s", exc)
            ok = await stream_reconnect(orch)
            self._last_reconnect_mono = asyncio.get_running_loop().time()
            if ok:
                self._market_retry_delay = 1.0
                self._market_retry_at = 0.0
                self._state = WatchdogState.HEALTHY
                self._log_restored("market")
            else:
                delay = self._market_retry_delay
                self._market_retry_at = self._last_reconnect_mono + random.SystemRandom().uniform(delay / 2, delay)
                self._market_retry_delay = min(30.0, delay * 2)

    def _log_incident(self, channel: str, reason: str, error: str) -> None:
        """Emite o primeiro aviso e um resumo a cada minuto por canal."""
        now = asyncio.get_running_loop().time()
        last, attempts = self._incidents.get(channel, (-float("inf"), 0))
        if now - last >= 60.0:
            logger.warning("DERIV | canal=%s | %s | tentativas=%d | ultimo_erro=%s", channel, reason, attempts, error)
            last = now
        self._incidents[channel] = (last, attempts + 1)

    def _log_restored(self, channel: str) -> None:
        """Resume a recuperacao e encerra a deduplicacao do incidente."""
        _, attempts = self._incidents.pop(channel)
        vars(self._orch).pop(f"_{channel}_reconnect_error", None)
        logger.info("DERIV | canal=%s | restaurado | tentativas=%d", channel, attempts)


async def stream_reconnect(orch: Any) -> bool:
    """Delega reconnect controlado ao StreamHandler."""
    stream = getattr(orch, "stream", None)
    if stream is None:
        return False
    reconnect = getattr(stream, "reconnect_stream", None)
    if not callable(reconnect):
        return False
    return bool(await reconnect(orch))


def build_watchdog(orch: Any) -> AetherWatchdog | None:
    """Instancia watchdog conforme configuracao do orquestrador."""
    if not watchdog_enabled(orch):
        return None
    cfg = _watchdog_cfg(orch)
    return AetherWatchdog(
        orch,
        stale_seconds=float(cfg.get("watchdog_stale_tick_seconds", 300.0)),
        poll_interval=float(cfg.get("watchdog_poll_interval_seconds", 5.0)),
        reconnect_cooldown_seconds=float(cfg.get("watchdog_reconnect_cooldown_seconds", 60.0)),
    )


async def start_ingestion_watchdog(orch: Any) -> None:
    """Inicia watchdog de ingestao no orquestrador."""
    watchdog = build_watchdog(orch)
    if watchdog is None:
        orch._ingestion_watchdog = None
        return
    orch._ingestion_watchdog = watchdog
    await watchdog.start()


async def stop_ingestion_watchdog(orch: Any) -> None:
    """Encerra watchdog de ingestao se ativo."""
    watchdog = getattr(orch, "_ingestion_watchdog", None)
    if isinstance(watchdog, AetherWatchdog):
        await watchdog.stop()
    orch._ingestion_watchdog = None
