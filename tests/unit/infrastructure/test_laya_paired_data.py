"""Valida fronteiras, aquecimento e integridade dos dados públicos do replay pareado."""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from tools import laya_paired_data as dataset


def _network(monkeypatch, transform):
    """Responde localmente usando a página exata solicitada pelo coletor."""
    socket = AsyncMock()

    async def receive():
        """Prepara a página incluindo o primeiro e o último epoch pedidos."""
        request = json.loads(socket.send.await_args.args[0])
        bars = [
            {"epoch": epoch, "open": "10", "high": "11", "low": "9", "close": "10"}
            for epoch in range(request["start"], request["end"] + 1, 300)
        ]
        return json.dumps(transform(bars))

    socket.recv.side_effect = receive
    connection = MagicMock()
    connection.__aenter__.return_value = socket
    monkeypatch.setattr(dataset.websockets, "connect", lambda *_args, **_kwargs: connection)
    return socket


@pytest.mark.asyncio
async def test_history_includes_warmup_and_targets_across_pages(monkeypatch):
    """A última barra é a vela-alvo da última decisão e cada epoch ocorre uma vez."""
    socket = _network(monkeypatch, lambda bars: {"candles": bars})
    start, end = 1_800_000, 1_800_000 + 2_010 * 300
    result = await dataset.collect(start, end)
    assert result["epoch"].to_list() == list(range(start - 250 * 300, end, 300))
    assert socket.send.await_count == 2


@pytest.mark.parametrize(
    "transform,error",
    [
        (lambda bars: {"candles": bars[1:]}, "incompleta"),
        (lambda bars: {"candles": [bars[0], *bars]}, "duplicada"),
        (lambda bars: {"candles": [*bars[:-1], dict(bars[-1], close="nan")]}, "OHLC"),
        (lambda _bars: {"error": {"code": "RateLimit"}}, "RateLimit"),
    ],
)
@pytest.mark.asyncio
async def test_history_rejects_incomplete_or_invalid_response(monkeypatch, transform, error):
    """Um dado ausente, inválido ou duplicado invalida a coleta."""
    _network(monkeypatch, transform)
    with pytest.raises(ValueError, match=error):
        await dataset.collect(1_800_000, 1_800_300)


@pytest.mark.asyncio
async def test_history_rejects_unaligned_interval():
    """As decisões devem coincidir com o fechamento M5."""
    with pytest.raises(ValueError, match="fronteiras M5"):
        await dataset.collect(1_800_001, 1_800_300)
