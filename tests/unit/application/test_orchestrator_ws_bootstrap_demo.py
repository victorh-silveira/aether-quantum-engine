from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.application.services.orchestrator import Orchestrator
from src.application.services.orchestrator.ws_bootstrap import (
    _resolve_rest_account_balance,
    open_broker_handshake,
    reconnect_broker,
    setup_trading_session,
    start_orchestrator_streams,
)
from src.infrastructure.api.deriv_rest_client import DerivAccount, DerivRestError, DerivTradingSession


@pytest.mark.asyncio
async def test_broker_reconnect_restores_contracts_and_rejects_wrong_identity(orch_config, monkeypatch):
    orch = Orchestrator(orch_config)
    orch.deriv_account_id = "DOT1"
    orch.state.active_contracts = {42: object()}
    orch.ws.ws = object()
    orch.ws.close = AsyncMock()
    orch.ws.subscribe = MagicMock()
    orch.ws.send = AsyncMock(return_value={"error": {"code": "Denied"}})
    orch.market_ws.close = AsyncMock()
    handshake = AsyncMock(return_value=DerivTradingSession("wss://example.org", 100, "DOT1"))
    monkeypatch.setattr("src.application.services.orchestrator.ws_bootstrap.open_broker_handshake", handshake)
    subscribe = AsyncMock(side_effect=ConnectionError("encerrada"))
    monkeypatch.setattr("src.application.services.orchestrator.ws_bootstrap.subscribe_open_contract", subscribe)
    orch.trade_handler.schedule_profit_table_audit = MagicMock()

    await reconnect_broker(orch)

    subscribe.assert_awaited_once_with(orch.ws, 42, timeout=10.0)
    orch.trade_handler.schedule_profit_table_audit.assert_called_once_with(orch, reason="broker_reconnect")
    orch.market_ws.close.assert_not_awaited()
    handshake.return_value = DerivTradingSession("wss://example.org", 100, "DOT2")
    with pytest.raises(ConnectionError, match="identidade"):
        await reconnect_broker(orch)


@pytest.mark.asyncio
async def test_account_override_must_match_the_configured_mode(orch_config):
    orch = Orchestrator(orch_config)
    orch.auth.mode = "demo"
    orch.auth.account_id_override = "REAL1"
    accounts = [DerivAccount("REAL1", 100, "real", "active", "USD")]
    orch.auth.rest_client = MagicMock(return_value=MagicMock(list_accounts=AsyncMock(return_value=accounts)))
    with pytest.raises(DerivRestError, match="incompativel"):
        await _resolve_rest_account_balance(orch)
    orch.auth.mode = "live"
    assert await _resolve_rest_account_balance(orch) == ("REAL1", 100)


@pytest.mark.asyncio
async def test_refresh_otp_rejects_account_change(orch_config):
    orch = Orchestrator(orch_config)
    orch.auth.open_trading_session = AsyncMock(
        side_effect=[
            DerivTradingSession("wss://example.org", 100, "DOT1"),
            DerivTradingSession("wss://example.org", 100, "DOT2"),
        ]
    )

    async def connect(url, *, uri_factory, **opts):
        await uri_factory()

    orch.ws.connect = AsyncMock(side_effect=connect)
    with pytest.raises(ConnectionError, match="identidade"):
        await open_broker_handshake(orch)


@pytest.mark.asyncio
async def test_market_startup_retry_leaves_broker_connected(orch_config, monkeypatch):
    orch = Orchestrator(orch_config)
    orch.ws.is_running = True
    orch.ws.connect = AsyncMock()
    orch.stream.start_candle_stream = AsyncMock(side_effect=[ConnectionError("1001"), None])
    orch.market_ws.connect = AsyncMock()
    monkeypatch.setattr("src.application.services.orchestrator.ws_bootstrap.asyncio.sleep", AsyncMock())
    assert await start_orchestrator_streams(orch)
    orch.market_ws.connect.assert_awaited_once()
    orch.ws.connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_setup_trading_session_reset_demo_balance_success(orch_config):
    orch = Orchestrator(orch_config)
    orch.auth.mode = "demo"
    session_zero = DerivTradingSession(
        ws_url="wss://api.derivws.com/trading/v1/options/ws/demo?otp=x",
        balance=0.0,
        account_id="DOT1",
    )
    session_reset = DerivTradingSession(
        ws_url="wss://api.derivws.com/trading/v1/options/ws/demo?otp=x",
        balance=10000.0,
        account_id="DOT1",
    )

    mock_client = MagicMock()
    mock_client._request = MagicMock(return_value={"data": {"balance": "10000.00"}})

    with (
        patch(
            "src.application.services.orchestrator.ws_bootstrap._resolve_rest_account_balance",
            AsyncMock(return_value=("DOT1", 0.0)),
        ),
        patch.object(orch.auth, "open_trading_session", AsyncMock(side_effect=[session_zero, session_reset])),
        patch.object(orch.auth, "rest_client", MagicMock(return_value=mock_client)),
    ):
        orch.ws.connect = AsyncMock()
        orch.market_ws.connect = AsyncMock()
        orch.ws.send = AsyncMock()
        orch.ws.subscribe = MagicMock()
        assert await setup_trading_session(orch) is True
        assert orch.state.balance == 10000.0
        assert orch.market_ws.connect.await_args.args[0].endswith("/ws/public")
        assert orch.ws.connect.await_args.args[0] == session_reset.ws_url


@pytest.mark.asyncio
async def test_setup_trading_session_reset_demo_balance_failure(orch_config):
    orch = Orchestrator(orch_config)
    orch.auth.mode = "demo"
    session_zero = DerivTradingSession(
        ws_url="wss://api.derivws.com/trading/v1/options/ws/demo?otp=x",
        balance=0.0,
        account_id="DOT1",
    )

    mock_client = MagicMock()
    mock_client._request = MagicMock(side_effect=RuntimeError("API Error"))

    with (
        patch(
            "src.application.services.orchestrator.ws_bootstrap._resolve_rest_account_balance",
            AsyncMock(return_value=("DOT1", 0.0)),
        ),
        patch.object(orch.auth, "open_trading_session", AsyncMock(return_value=session_zero)),
        patch.object(orch.auth, "rest_client", MagicMock(return_value=mock_client)),
    ):
        orch.ws.connect = AsyncMock()
        orch.market_ws.connect = AsyncMock()
        orch.ws.send = AsyncMock()
        orch.ws.subscribe = MagicMock()
        assert await setup_trading_session(orch) is True
        assert orch.state.balance == 0.0
