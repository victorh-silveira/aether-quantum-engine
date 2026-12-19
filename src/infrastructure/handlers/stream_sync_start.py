"""Sincronizacao inicial MACRO/MICRO/MINI do StreamHandler."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from src.domain.symbols.drift_symbols import symbol_display_name
from src.infrastructure.handlers.history_fetch import parse_history_fetch_config
from src.infrastructure.handlers.stream_timeframe import (
    granularity_label,
    resolve_micro_fetch_count,
    resolve_mini_fetch_count,
    subscribe_candle_streams,
    subscribe_tick_streams,
)


def _resolve_macro_d1_cap(handler: Any) -> int:
    """Teto de velas D1 (API/sinteticos ~1 ano); nao herda piso de inferencia micro."""
    history = handler.config.get("history_bars")
    macro_cap = int(history) if history is not None else 365
    return max(1, min(365, macro_cap))


def _resolve_sync_targets(handler: Any) -> tuple[int, int, int]:
    """Define quantas velas buscar para aquecer o ciclo e o histórico diário."""
    lean = bool(handler.config.get("_startup_train_lean"))
    startup = handler.config.get("_startup_fetch_count")
    micro_default = resolve_micro_fetch_count(handler.config)
    micro_count = max(1, int(startup)) if startup is not None else micro_default
    sync_macro = handler.config.get("sync_macro_history", True)
    if not bool(sync_macro) or lean:
        return 0, micro_count, 0 if lean else resolve_mini_fetch_count(handler.config)
    macro_g = int(getattr(handler, "macro_granularity", 0) or 0)
    micro_g = int(getattr(handler, "micro_granularity", 0) or 0)
    if macro_g == micro_g:
        return 0, micro_count, resolve_mini_fetch_count(handler.config)
    if macro_g >= 86400:
        macro_cap = _resolve_macro_d1_cap(handler)
        if "fetch_count" in handler.config:
            macro_count = max(1, min(macro_cap, int(handler.config["fetch_count"])))
        else:
            macro_count = macro_cap
    else:
        macro_count = handler._resolve_fetch_count()
    mini_count = resolve_mini_fetch_count(handler.config)
    return macro_count, micro_count, mini_count


async def sync_triple_candle_history(handler: Any, callback) -> None:
    """Busca historico triplo, assina fluxos e marca sincronia no handler."""
    macro_count, micro_count, mini_count = _resolve_sync_targets(handler)
    quiet = handler._history_sync_quiet(max(macro_count, micro_count, mini_count, 1))
    handler.is_synchronized = False
    if not handler.ws.is_running:
        raise ConnectionError("STREAM: WebSocket desconectado antes da sincronização.")
    _ = quiet
    sync_log = handler.logger.debug
    sync_log(
        "DATA: Sync historico | %d ativo(s) | macro=%ds micro=%ds mini=%ds%s",
        len(handler.symbols),
        handler.macro_granularity,
        handler.micro_granularity,
        handler.mini_granularity,
        " (lean)" if bool(handler.config.get("_startup_train_lean")) else "",
    )
    fetch_cfg = parse_history_fetch_config(handler.config)
    total = len(handler.symbols)
    sync_started = time.monotonic()
    max_concurrency = max(1, int(fetch_cfg.get("max_concurrency", 4)))
    sem = asyncio.Semaphore(max_concurrency)
    symbol_delay = float(fetch_cfg["symbol_delay"])
    worker_delay = float(
        fetch_cfg.get("worker_delay_seconds", min(symbol_delay, 0.25) if max_concurrency > 1 else symbol_delay)
    )

    async def _sync_symbol(index: int, symbol: str) -> None:
        """Sincroniza historico OHLC de um ativo sob semaforo de concorrencia."""
        async with sem:
            disp_name = symbol_display_name(symbol)
            sym_label = f"{disp_name} ({symbol})" if disp_name != symbol else symbol
            sync_log("DATA: %s (%d/%d) iniciando", sym_label, index, total)
            if macro_count > 0:
                await handler._fetch_symbol_history(
                    symbol, macro_count, granularity=handler.macro_granularity, store=handler.macro_candles, quiet=quiet
                )
            if micro_count > 0:
                await handler._fetch_symbol_history(
                    symbol, micro_count, granularity=handler.micro_granularity, store=handler.micro_candles, quiet=quiet
                )
            if macro_count == 0 and handler.macro_granularity == handler.micro_granularity:
                handler.macro_candles[symbol] = list(handler.micro_candles.get(symbol, []))
            elif macro_count == 0:
                handler.macro_candles.setdefault(symbol, [])
            if mini_count > 0:
                if (
                    handler.mini_granularity == handler.micro_granularity
                    and micro_count >= mini_count
                    and handler.micro_candles.get(symbol)
                ):
                    handler.mini_candles[symbol] = list(handler.micro_candles[symbol])[-mini_count:]
                else:
                    await handler._fetch_symbol_history(
                        symbol,
                        mini_count,
                        granularity=handler.mini_granularity,
                        store=handler.mini_candles,
                        quiet=quiet,
                    )
            sync_log(
                "DATA: %s (%d/%d) | %s:%d %s:%d",
                sym_label,
                index,
                total,
                granularity_label(handler.macro_granularity),
                len(handler.macro_candles[symbol]),
                granularity_label(handler.micro_granularity),
                len(handler.micro_candles[symbol]),
            )
            if worker_delay > 0:
                await asyncio.sleep(worker_delay)

    await asyncio.gather(*(_sync_symbol(index, symbol) for index, symbol in enumerate(handler.symbols, start=1)))
    handler.last_sync_duration_seconds = max(0.0, time.monotonic() - sync_started)
    if handler.symbols:
        sym0 = handler.symbols[0]
        sync_log(
            "DATA | Buffer %d ativo(s) | %s:%d %s:%d",
            len(handler.symbols),
            granularity_label(handler.macro_granularity),
            len(handler.macro_candles.get(sym0, [])),
            granularity_label(handler.micro_granularity),
            len(handler.micro_candles.get(sym0, [])),
        )
    if not handler.ws.is_running:
        raise ConnectionError("STREAM: WebSocket desconectado após sincronização histórica.")
    handler.ws.subscribe("ohlc", handler._on_candle)
    handler.ws.subscribe("tick", handler._on_tick)
    handler.candle_callback = callback
    if macro_count > 0 and handler.macro_granularity != handler.micro_granularity:
        await subscribe_candle_streams(handler.ws, handler.symbols, handler.macro_granularity)
    await subscribe_candle_streams(handler.ws, handler.symbols, handler.micro_granularity)
    if (
        mini_count > 0 or not bool(handler.config.get("_startup_train_lean"))
    ) and handler.mini_granularity != handler.micro_granularity:
        await subscribe_candle_streams(handler.ws, handler.symbols, handler.mini_granularity)
    await subscribe_tick_streams(handler.ws, handler.symbols)
    handler.is_synchronized = True
    handler.logger.debug("DATA: Sincronia concluída. Buffer histórico em conformidade.")
