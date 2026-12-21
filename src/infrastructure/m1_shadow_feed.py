"""Consulta pública de propostas M1 e ticks do R_10 sem envio de ordens."""

import asyncio
import math
from typing import Any

from src.domain.models.trade import TradeDirection
from src.infrastructure.api.websocket_manager import WebSocketManager
from src.infrastructure.handlers.trade_handler_requests import build_proposal_request


def _number(value: Any) -> float:
    """Exige medida positiva finita."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("Medida ausente ou inválida")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("Medida fora dos limites")
    return number


def _epoch(value: Any) -> int:
    """Valida segundos inteiros."""
    number = _number(value)
    if not number.is_integer():
        raise ValueError("Epoch fracionário")
    return int(number)


def _section(response: dict[str, Any], key: str) -> dict[str, Any]:
    """Rejeita respostas incompletas."""
    data = response.get(key)
    if "error" in response or not isinstance(data, dict):
        raise ValueError("Resposta Deriv inválida")
    return data


class ShadowQuoteDataError(ValueError):
    """Identifica uma resposta de proposta inválida sem expor o payload."""

    def __init__(self, code: str, detail: str = "") -> None:
        """Separa o código persistível do detalhe para diagnóstico."""
        self.code = code
        super().__init__(detail or code)


async def _quote(ws: WebSocketManager, direction: TradeDirection, boundary: int) -> dict[str, float]:
    """Extrai preço e tempos observados da proposta."""
    request = build_proposal_request("R_10", direction, 1.0, {"duration": 1, "duration_unit": "m"})
    data = _section(await ws.send(request), "proposal")
    ask = _number(data.get("ask_price"))
    payout = _number(data.get("payout"))
    start = _epoch(data.get("date_start"))
    expiry = _epoch(data.get("date_expiry"))
    spot_time = _epoch(data.get("spot_time"))
    if ask != 1 or payout <= ask:
        raise ShadowQuoteDataError("preco_ou_retorno")
    if not boundary <= start < boundary + 60 or expiry != start + 60 or not 0 <= start - spot_time <= 2:
        raise ShadowQuoteDataError("janela_da_proposta")
    return {
        "ask": ask,
        "payout": payout,
        "start": start,
        "expiry": expiry,
        "spot_time": spot_time,
        "spot": _number(data.get("spot")),
    }


async def observe(ws: WebSocketManager, boundary: int) -> dict[str, dict[str, float]]:
    """Obtém propostas simultâneas para o mesmo instante e spot."""
    call, put = await asyncio.gather(
        _quote(ws, TradeDirection.CALL, boundary), _quote(ws, TradeDirection.PUT, boundary), return_exceptions=True
    )
    if isinstance(call, BaseException):
        raise call
    if isinstance(put, BaseException):
        raise put
    diffs = [f"{key}={call[key]}/{put[key]}" for key in ("spot", "spot_time", "start") if call[key] != put[key]]
    if diffs:
        raise ShadowQuoteDataError("par_divergente", f"Propostas divergentes: {', '.join(diffs)}")
    return {"call": call, "put": put}


async def ticks(ws: WebSocketManager, start: int, end: int) -> list[tuple[int, float]]:
    """Lê ticks reais em ordem cronológica sem interpolação."""
    response = await ws.send({"ticks_history": "R_10", "start": start, "end": end, "style": "ticks"})
    history = _section(response, "history")
    times, prices = history.get("times"), history.get("prices")
    if not isinstance(times, list) or not isinstance(prices, list) or not times:
        raise ValueError("Histórico indisponível")
    result = []
    previous = start - 1
    for timestamp, price in zip(times, prices, strict=True):
        epoch = _epoch(timestamp)
        if not previous < epoch <= end:
            raise ValueError("Tick fora de ordem ou da janela")
        result.append((epoch, _number(price)))
        previous = epoch
    return result
