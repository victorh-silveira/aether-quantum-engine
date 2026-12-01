"""Verifica o bloqueio de compra entre processos e as precondicoes de envio."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator.execution_manager import ExecutionManager
from src.application.services.orchestrator.purchase_intent import PurchaseIntent
from src.domain.models.trade import TradeDirection
from src.infrastructure.handlers.trade_handler_errors import PurchaseOutcomeUnknownError, StaleProposalSessionError


@pytest.mark.asyncio
async def test_purchase_intent_survives_new_executor(monkeypatch):
    rows = {}

    async def set_value(key, value, *, nx=False, ex=None):
        if nx:
            return rows.setdefault(key, value) is value
        assert ex == 900
        rows[key] = value
        return True

    client = SimpleNamespace(
        set=AsyncMock(side_effect=set_value),
        get=AsyncMock(side_effect=rows.get),
        delete=AsyncMock(side_effect=rows.pop),
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.purchase_intent.get_redis_client", AsyncMock(return_value=client)
    )
    orch = SimpleNamespace(
        deriv_account_id="demo",
        ws=SimpleNamespace(is_running=True),
        market_ws=SimpleNamespace(is_running=True),
        stream=SimpleNamespace(is_synchronized=True),
        state=SimpleNamespace(active_contracts={}),
    )
    first = PurchaseIntent(orch, "R_10", 300, "CALL")
    retry = PurchaseIntent(orch, "R_10", 600, "PUT")
    await first.reserve("proposal-1", 10)
    with pytest.raises(RuntimeError, match="intencao anterior"):
        await retry.reserve("proposal-2", 10)
    await retry.release()
    assert rows
    await first.release()
    await retry.reserve("proposal-2", 10)
    assert rows
    await retry.confirm()
    with pytest.raises(RuntimeError, match="vela ja executada"):
        await retry.reserve("proposal-3", 10)
    orch.market_ws.is_running = False
    with pytest.raises(RuntimeError, match="canais Deriv"):
        retry.ensure_ready()
    orch.market_ws.is_running = True
    orch.state.active_contracts[1] = object()
    with pytest.raises(RuntimeError, match="liquidacao pendente"):
        retry.ensure_ready()


@pytest.mark.asyncio
async def test_quarantine_audit_checks_broker_after_900_seconds(monkeypatch, caplog):
    mock_portfolio = AsyncMock(return_value=[{"contract_id": 25, "proposal_id": "original"}])
    mock_history = AsyncMock(return_value=[])
    module = "src.application.services.orchestrator.purchase_intent"
    monkeypatch.setattr(f"{module}.fetch_portfolio", mock_portfolio)
    monkeypatch.setattr(f"{module}.fetch_profit_table", mock_history)
    monkeypatch.setattr(f"{module}.time.time", lambda: 1000.0)
    intent = PurchaseIntent(SimpleNamespace(ws=object(), deriv_account_id="demo"), "R_10", 300, "CALL")
    await intent.audit_unconfirmed(None)
    await intent.audit_unconfirmed(json.dumps({"requested_at": 101}))
    mock_portfolio.assert_not_awaited()
    payload = json.dumps({"requested_at": 100, "epoch": 300, "proposal": "original"})
    await intent.audit_unconfirmed(payload)
    mock_history.assert_awaited_once()
    assert "25" in caplog.text
    mock_portfolio.side_effect = TimeoutError
    await intent.audit_unconfirmed(payload)
    assert "auditoria de compra incerta falhou" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("ambiguous", [False, True])
async def test_executor_requotes_stale_proposal_and_persists_contract_before_unlock(monkeypatch, ambiguous):
    orch = MagicMock()
    orch.market_ws = object()
    orch.config = {}
    orch.deriv_account_id = "DOT1"
    orch.trading_transport = "ws"
    orch.business_instrumentor = None
    orch.risk_manager.contract_to_symbol = {}
    contract = SimpleNamespace(contract_id=42, buy_price=10.0, payout=18.0, entry_spot=None)
    order_result = PurchaseOutcomeUnknownError("timeout") if ambiguous else contract
    confirmation = AsyncMock()

    async def buy(_, __, stake, *, params):
        assert params["entry_window_seconds"] == 30
        if orch.trade_handler.buy_with_parameters.await_count == 1:
            raise StaleProposalSessionError
        if ambiguous:
            raise order_result
        params["_purchase_intent"].confirm = confirmation
        return order_result

    orch.trade_handler.buy_with_parameters = AsyncMock(side_effect=buy)
    orders = "src.application.services.orchestrator.execution_orders"
    manager = "src.application.services.orchestrator.execution_manager"
    monkeypatch.setattr(f"{orders}._subscribe_open_contract_background", AsyncMock())
    persist = AsyncMock(side_effect=lambda *args, **kwargs: confirmation.assert_not_awaited())
    monkeypatch.setattr(f"{manager}.save_full_state", persist)
    monkeypatch.setattr(f"{manager}.register_confirmed_contract", AsyncMock(return_value=False))
    decision = SimpleNamespace(
        symbol="R_10",
        direction=TradeDirection.PUT,
        probability=0.6,
        prob_call=0.4,
        prob_put=0.6,
        confidence=0.6,
        latency_ms=20,
        model_version="laya",
    )
    executor = ExecutionManager(orch)
    if ambiguous:
        with pytest.raises(PurchaseOutcomeUnknownError):
            await executor.execute_laya_order(decision, 10, 300)
        persist.assert_not_awaited()
        confirmation.assert_not_awaited()
    else:
        assert await executor.execute_laya_order(decision, 10, 300)
        persist.assert_awaited_once_with(orch, raise_on_timeout=True)
        confirmation.assert_awaited_once()
    assert orch.trade_handler.buy_with_parameters.await_count == 2
