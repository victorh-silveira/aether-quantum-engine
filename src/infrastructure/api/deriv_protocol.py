"""Contratos compartilhados dos envelopes WebSocket da Deriv."""

import math
import re
import time
from collections import deque
from typing import Any


class DerivProtocolError(RuntimeError):
    """Envelope incompatível com a operação solicitada."""


class DerivRejectedError(RuntimeError):
    """Rejeição explícita de uma operação pelo broker."""


class DerivRateLimitError(RuntimeError):
    """Orçamento local da família de operações esgotado."""


_COMMANDS = frozenset(
    {
        "active_symbols",
        "balance",
        "buy",
        "cancel",
        "contracts_for",
        "forget",
        "forget_all",
        "payout_currencies",
        "ping",
        "portfolio",
        "profit_table",
        "proposal",
        "proposal_open_contract",
        "sell",
        "statement",
        "ticks",
        "ticks_history",
        "time",
        "transaction",
    }
)


def validate_request(command: str, request: dict) -> None:
    """Valida campos de mercado e negociação antes do envio."""
    if command == "proposal":
        symbol = request.get("underlying_symbol")
        currency = request.get("currency")
        if not isinstance(symbol, str) or not re.fullmatch(r"\w{2,30}", symbol):
            raise DerivProtocolError("Deriv proposal: símbolo inválido")
        if not isinstance(currency, str) or not re.fullmatch(r"[A-Z0-9]{2,12}", currency):
            raise DerivProtocolError("Deriv proposal: moeda inválida")
        amount = request.get("amount")
        if type(amount) not in (float, int) or not math.isfinite(amount) or amount <= 0:
            raise DerivProtocolError("Deriv proposal: valor inválido")
        if request.get("contract_type") in {"CALL", "PUT"} and (
            type(request.get("duration")) is not int
            or request["duration"] <= 0
            or request.get("duration_unit") not in {"s", "m", "h", "d", "t"}
        ):
            raise DerivProtocolError("Deriv proposal: duração inválida")
    elif command == "buy":
        price = request.get("price")
        if type(price) not in (int, float) or not math.isfinite(price) or price <= 0:
            raise DerivProtocolError("Deriv buy: preço inválido")


def response_kind(command: str, request: dict) -> str:
    """Devolve o tipo da resposta inicial, incluindo os estilos do histórico."""
    if command == "ticks_history":
        return "candles" if request.get("style") == "candles" else "history"
    if command == "ticks":
        return "tick"
    return command


def validate_response(command: str, request: dict, response: Any) -> dict:
    """Correlaciona o envelope com a operação e preserva rejeições explícitas."""
    if not isinstance(response, dict):
        raise DerivProtocolError(f"Deriv {command}: envelope inválido")
    if command not in _COMMANDS:
        return response
    expected = response_kind(command, request)
    kind = response.get("msg_type")
    if kind is not None and kind not in (expected, command):
        raise DerivProtocolError(f"Deriv {command}: resposta de outra operação")
    if "error" in response:
        if not isinstance(response["error"], dict) or not response["error"]:
            raise DerivProtocolError(f"Deriv {command}: rejeição inválida")
    elif expected not in response:
        raise DerivProtocolError(f"Deriv {command}: campo {expected} ausente")
    return response


def response_rows(response: Any, command: str, field: str) -> list[dict]:
    """Distingue coleção vazia válida de falha, inclusive em adaptadores de teste."""
    envelope = validate_response(command, {}, response)
    if "error" in envelope:
        raise DerivRejectedError(f"Deriv {command}: operação rejeitada")
    body = envelope[command]
    rows = body.get(field) if isinstance(body, dict) else None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise DerivProtocolError(f"Deriv {command}: coleção {field} inválida")
    return rows


async def query_profit_table(ws: Any, *, limit: int, offset: int = 0, timeout: float) -> list[dict]:
    """Busca uma página validada de resultados oficiais."""
    command = {"profit_table": 1, "description": 1, "limit": min(500, max(1, int(limit))), "offset": int(offset)}
    return response_rows(await ws.send(command, timeout=timeout), "profit_table", "transactions")


def parse_balance(response: Any) -> float:
    """Normaliza o saldo da conta a partir do envelope autenticado."""
    envelope = validate_response("balance", {}, response)
    if "error" in envelope:
        raise DerivRejectedError("Deriv balance: operação rejeitada")
    try:
        amount = float(envelope["balance"]["balance"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DerivProtocolError("Deriv balance: valor inválido") from exc
    if not math.isfinite(amount):
        raise DerivProtocolError("Deriv balance: valor inválido")
    return amount


def admit_request(history: dict[str, deque[float]], command: str, now: float, request: dict | None = None) -> None:
    """Contabiliza operações de negociação e histórico em janelas móveis."""
    if command in {"proposal", "proposal_open_contract", "buy", "sell"}:
        family, limit = "proposal", 80 if command == "proposal_open_contract" else 75
    elif command in {"portfolio", "profit_table", "statement"} or (
        command == "ticks_history"
        and any(
            str(value).isdigit() and int(value) < time.time() - 60 * 86400
            for value in ((request or {}).get("start"), (request or {}).get("end"))
        )
    ):
        family, limit = "history", 30
    else:
        return
    entries = history[family]
    while entries and entries[0] <= now - 60.0:
        entries.popleft()
    if len(entries) >= limit:
        raise DerivRateLimitError(f"WSS: limite local de chamadas atingido ({family})")
    entries.append(now)
