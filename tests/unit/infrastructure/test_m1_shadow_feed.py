"""Contratos de leitura do mercado M1."""

from unittest.mock import AsyncMock

import pytest

from src.infrastructure.m1_shadow_feed import observe, ticks


QUOTE = {"ask_price": "1", "payout": 1.88, "spot_time": 120, "spot": 5000, "date_start": 121, "date_expiry": 181}


@pytest.mark.asyncio
async def test_propostas() -> None:
    """Confirma parâmetros e ausência de compras."""
    ws = AsyncMock()
    ws.send.return_value = {"proposal": QUOTE}
    result = await observe(ws, 120)
    for call, direction in zip(ws.send.await_args_list, ("CALL", "PUT"), strict=True):
        assert call.args[0] == {
            "proposal": 1,
            "amount": 1,
            "basis": "stake",
            "contract_type": direction,
            "currency": "USD",
            "underlying_symbol": "R_10",
            "duration": 1,
            "duration_unit": "m",
        }
        assert result[direction.lower()] == {
            "ask": 1,
            "payout": 1.88,
            "spot_time": 120,
            "spot": 5000,
            "start": 121,
            "expiry": 181,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"spot": 5001},
        {"spot": True},
        {"spot": float("nan")},
        {"ask_price": 2},
        {"payout": 1},
        {"date_start": 119},
        {"date_expiry": 182},
        {"spot_time": 117},
        {"spot_time": 120.5},
    ],
)
async def test_proposta_invalida(change: dict[str, object]) -> None:
    """Recusa pares inconsistentes."""
    ws = AsyncMock()
    ws.send.side_effect = [{"proposal": QUOTE}, {"proposal": QUOTE | change}]
    with pytest.raises(ValueError) as exc_info:
        await observe(ws, 120)
    if change == {"spot": 5001}:
        assert "Propostas divergentes: spot=5000.0/5001.0" in str(exc_info.value)


@pytest.mark.asyncio
async def test_historico() -> None:
    """Preserva a sequência dos ticks."""
    ws = AsyncMock()
    ws.send.return_value = {"history": {"times": [120, 122], "prices": ["5000", 5001]}}
    assert await ticks(ws, 120, 122) == [(120, 5000), (122, 5001)]
    ws.send.assert_awaited_once_with({"ticks_history": "R_10", "start": 120, "end": 122, "style": "ticks"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        {},
        {"history": {"times": [], "prices": []}},
        {"history": {"times": [120], "prices": []}},
        {"history": {"times": [120, 120], "prices": [1, 2]}},
        {"history": {"times": [124], "prices": [1]}},
    ],
)
async def test_historico_invalido(response: dict[str, object]) -> None:
    """Rejeita histórico incompleto e fora da janela."""
    ws = AsyncMock()
    ws.send.return_value = response
    with pytest.raises(ValueError):
        await ticks(ws, 120, 122)


@pytest.mark.asyncio
async def test_primeira_proposta_fora_da_janela():
    from src.infrastructure.m1_shadow_feed import ShadowQuoteDataError

    ws = AsyncMock()
    ws.send.side_effect = [{"proposal": QUOTE | {"date_expiry": 182}}, {"proposal": QUOTE}]
    with pytest.raises(ShadowQuoteDataError) as exc:
        await observe(ws, 120)
    assert exc.value.code == "janela_da_proposta"
    assert ws.send.await_count == 2
