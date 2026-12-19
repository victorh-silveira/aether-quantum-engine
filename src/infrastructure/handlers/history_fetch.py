"""Paginacao resiliente de ticks_history com throttling e retry."""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime
from typing import TYPE_CHECKING, Any

from src.application.services.infra_timing_config import resolve_history_fetch_config
from src.domain.models.market_data import Candle
from src.domain.symbols.drift_symbols import symbol_display_name
from src.infrastructure.api.deriv_protocol import DerivProtocolError


if TYPE_CHECKING:
    from src.infrastructure.api.websocket_manager import WebSocketManager


def parse_history_fetch_config(config: dict) -> dict[str, float | int]:
    """Resolve ou aplica parse history fetch config."""
    api = config.get("api_config") if isinstance(config, dict) else None
    if not isinstance(api, dict):
        api = config if isinstance(config, dict) else None
    cfg = resolve_history_fetch_config(api if isinstance(api, dict) else None)
    return {
        "chunk_size": max(1, int(cfg["chunk"])),
        "chunk_delay": max(0.0, float(cfg["delay_seconds"])),
        "symbol_delay": max(0.0, float(cfg["symbol_delay_seconds"])),
        "max_retries": max(1, int(cfg["rate_limit_retries"])),
        "backoff_base": max(1.0, float(cfg["rate_limit_backoff"])),
        "backoff_cap": max(1.0, float(cfg["rate_limit_max_delay"])),
    }


def is_rate_limit_error(payload: dict) -> bool:
    """Indica erro de rate limit da Deriv em resposta ticks_history."""
    err = payload.get("error")
    if not err:
        return False
    if isinstance(err, dict):
        msg = str(err.get("message", ""))
        code = str(err.get("code", ""))
    else:
        msg = str(err)
        code = ""
    text = f"{msg} {code}".lower()
    return "rate limit" in text


def is_timeout_error(payload: dict) -> bool:
    """Indica timeout transitivo da Deriv em resposta ticks_history."""
    err = payload.get("error")
    if not err:
        return False
    text = f"{err.get('message', '')} {err.get('code', '')}".lower() if isinstance(err, dict) else str(err).lower()
    return "timed out" in text or "timeout" in text


def candles_from_payload(symbol: str, history: list[dict]) -> list[Candle]:
    """Converte candles da API em objetos Candle ordenados por epoch."""
    if not isinstance(history, list):
        raise DerivProtocolError("Deriv candles: coleção inválida")
    batch: dict[int, Candle] = {}
    for row in history:
        try:
            epoch = int(str(row["epoch"]))
            prices = [float(row[key]) for key in ("open", "high", "low", "close")]
            timestamp = datetime.fromtimestamp(epoch)
        except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
            raise DerivProtocolError("Deriv candles: linha inválida") from exc
        if epoch <= 0 or not all(math.isfinite(price) for price in prices):
            raise DerivProtocolError("Deriv candles: epoch ou preço inválido")
        batch[epoch] = Candle(symbol, *prices, timestamp, epoch)
    return [batch[epoch] for epoch in sorted(batch)]


def merge_candle_pages(existing: list[Candle], batch: list[Candle]) -> list[Candle]:
    """Une paginas por epoch unico em ordem ascendente."""
    if not batch:
        return existing
    if not existing:
        return list(batch)
    by_epoch: dict[int, Candle] = {int(c.epoch): c for c in existing}
    for candle in batch:
        by_epoch[int(candle.epoch)] = candle
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


async def fetch_paginated_candle_history(
    ws: WebSocketManager,
    *,
    symbol: str,
    granularity: int,
    target: int,
    fetch_cfg: dict[str, float | int],
    logger: logging.Logger,
    existing: list[Candle] | None = None,
    quiet: bool = False,
) -> list[Candle]:
    """Busca historico OHLC paginado com delay entre paginas e retry em rate limit."""
    merged = list(existing or [])
    goal = max(1, int(target))
    if len(merged) >= goal:
        return merged[-goal:]
    chunk_size = int(fetch_cfg["chunk_size"])
    end: str | int = int(merged[0].epoch) - 1 if merged else "latest"
    chunk_delay = float(fetch_cfg["chunk_delay"])
    max_retries = int(fetch_cfg["max_retries"])
    backoff_base = float(fetch_cfg["backoff_base"])
    backoff_cap = float(fetch_cfg["backoff_cap"])
    chunk_index = 0
    progress_log = logger.debug if quiet else logger.info

    while len(merged) < goal:
        chunk_index += 1
        need = min(chunk_size, goal - len(merged))
        request = {
            "ticks_history": symbol,
            "end": end,
            "style": "candles",
            "granularity": granularity,
            "count": need,
        }
        res: dict[str, Any] | None = None
        attempt = -1
        while True:
            attempt += 1
            try:
                res = await ws.send(request)
            except TimeoutError:
                if attempt >= min(max_retries, 2):
                    logger.error(
                        "DATA | timeout persistente %s | granularity=%ss | pagina=%d",
                        symbol,
                        granularity,
                        chunk_index,
                    )
                    raise
                delay = min(backoff_cap, backoff_base**attempt)
                logger.warning(
                    "DATA | timeout %s | granularity=%ss | pagina=%d | retry %d/2 em %.2fs",
                    symbol,
                    granularity,
                    chunk_index,
                    attempt + 1,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            if not res.get("error"):
                break
            if (is_rate_limit_error(res) or is_timeout_error(res)) and attempt < max_retries:
                delay = min(backoff_cap, chunk_delay * (backoff_base ** (attempt + 1)))
                logger.warning(
                    "DATA | %s %s | retry %d/%d em %.2fs",
                    "rate limit" if is_rate_limit_error(res) else "timeout",
                    symbol,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            logger.error(
                "DATA | historico %s falhou | granularity=%ss | %s",
                symbol,
                granularity,
                res["error"].get("message", res["error"]) if isinstance(res["error"], dict) else res["error"],
            )
            return merged[-goal:] if len(merged) > goal else merged

        history = res.get("candles", []) if res else []
        if not history:
            break
        batch = candles_from_payload(symbol, history)
        before_merge = len(merged)
        merged = merge_candle_pages(merged, batch)
        if len(merged) <= before_merge:
            break
        disp_name = symbol_display_name(symbol)
        sym_label = f"{disp_name} ({symbol})" if disp_name != symbol else symbol
        if chunk_index == 1 or chunk_index % 10 == 0 or len(merged) >= goal:
            progress_log(
                "DATA | %s | g=%ss | %d/%d velas",
                sym_label,
                granularity,
                len(merged),
                goal,
            )
        end = int(batch[0].epoch) - 1
        if chunk_delay > 0:
            await asyncio.sleep(chunk_delay)

    if len(merged) > goal:
        merged = merged[-goal:]
    if len(merged) < goal:
        disp_name = symbol_display_name(symbol)
        sym_label = f"{disp_name} ({symbol})" if disp_name != symbol else symbol
        progress_log(
            "DATA | %s | g=%ss | historico API esgotado em %d/%d velas",
            sym_label,
            granularity,
            len(merged),
            goal,
        )
    return merged
