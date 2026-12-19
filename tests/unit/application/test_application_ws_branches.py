"""Bootstrap com recursos existentes e reconexão dispensada por canal saudável."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import ws_bootstrap as bootstrap


@pytest.mark.asyncio
async def test_setup_preserva_contrato_ativo_sem_socket_anterior(monkeypatch):
    """A seleção de conta não sobrescreve saldo enquanto existir contrato ativo."""
    ws = SimpleNamespace(ws=None, close=AsyncMock())
    orch = SimpleNamespace(
        config={},
        infra=object(),
        ws=ws,
        auth=object(),
        trade_handler=SimpleNamespace(),
        state=SimpleNamespace(active_contracts={1: object()}, balance=90),
        logger=MagicMock(),
        risk_manager=SimpleNamespace(initial_bankroll=100),
        _is_initial_boot=False,
    )
    for name in (
        "validate_infra_services",
        "restore_orchestrator_state",
        "open_public_market_handshake",
        "bootstrap_active_session_targets",
        "subscribe_account_transactions",
    ):
        monkeypatch.setattr(bootstrap, name, AsyncMock())
    monkeypatch.setattr(bootstrap, "_resolve_rest_account_balance", AsyncMock(return_value=("demo", 100)))
    monkeypatch.setattr(bootstrap, "_try_optional_otp_trading_ws", AsyncMock(return_value=False))
    assert await bootstrap.setup_trading_session(orch)
    assert orch.state.balance == 90
    ws.close.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("separate", [True, False])
async def test_stream_retenta_com_canal_ja_conectado(monkeypatch, separate):
    """A primeira falha do stream não força reconexão de um canal já saudável."""
    ws = SimpleNamespace(is_running=True, subscribe=MagicMock())
    orch = SimpleNamespace(
        ws=ws,
        config={},
        symbols=["R_10"],
        logger=MagicMock(),
        _on_candle=MagicMock(),
        _on_contract_update=MagicMock(),
        stream=SimpleNamespace(config={}, start_candle_stream=AsyncMock(side_effect=[ConnectionError(), None])),
    )
    if separate:
        orch.market_ws = SimpleNamespace(is_running=True)
    monkeypatch.setattr(bootstrap.asyncio, "sleep", AsyncMock())
    reopen = AsyncMock()
    monkeypatch.setattr(bootstrap, "open_public_market_handshake", reopen)
    assert await bootstrap.start_orchestrator_streams(orch)
    reopen.assert_not_awaited()
