"""Retomada por conta e troca explícita da sessão financeira."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import account_session as sessions
from src.domain.risk.risk_manager import RiskManager
from src.infrastructure.state.redis_state_store import RedisStateStore


def _orch():
    risk = RiskManager()
    risk.reset_session(100)
    risk.pending_loss = 3
    risk.total_session_profit = -3
    return SimpleNamespace(
        risk_manager=risk,
        state=SimpleNamespace(balance=97, active_contracts={}),
        state_store=AsyncMock(),
        state_mgr=MagicMock(),
        logger=MagicMock(),
        config={},
        deriv_account_id="demo",
        trading_transport="ws",
        ws=AsyncMock(),
        _session_targets_bootstrapped=True,
        _session_commands=[],
        _virtual_loss_processed_epoch=60,
    )


def test_resume_syncs_business_metrics():
    orch = _orch()
    orch.config = {"risk_management": {"params": {"stop_win_pct": 0.02}}}
    bm = MagicMock()
    orch.business_metrics = bm
    sessions.resume_snapshot(orch, {"active_contracts": {}, "balance": 97, "risk": orch.risk_manager.get_state()})
    bm.set_session_targets.assert_called_once_with(100.0, 2.0)
    bm.update_balance.assert_called_once_with(97.0)
    assert bm._total_pnl == -3.0


def test_account_scope():
    sessions.bind_account(SimpleNamespace(state_store=object()), "X")
    store = RedisStateStore(url="redis://localhost")
    store.bind_account("A")
    store.bind_account("A")
    assert store._full_key("x").endswith(":A:x")
    with pytest.raises(ValueError):
        store.bind_account("B")


@pytest.mark.asyncio
async def test_resume_and_reset(monkeypatch):
    orch = _orch()
    monkeypatch.setenv("AETHER_NEW_SESSION", "new1")
    monkeypatch.setattr(sessions, "fetch_portfolio", AsyncMock(return_value=[]))
    orch.state_store.purchase_pending.return_value = False
    await sessions.start_requested_session(orch)
    assert orch.risk_manager.pending_loss == 0
    assert orch.risk_manager.initial_bankroll == 97
    assert orch._virtual_loss_processed_epoch == 0
    orch.risk_manager.pending_loss = 1
    await sessions.start_requested_session(orch)
    assert orch.risk_manager.pending_loss == 1


@pytest.mark.asyncio
async def test_session_guards(monkeypatch):
    orch = _orch()
    monkeypatch.setenv("AETHER_NEW_SESSION", "!")
    with pytest.raises(ValueError):
        await sessions.start_requested_session(orch)
    monkeypatch.setenv("AETHER_NEW_SESSION", "test")
    orch.state_store.purchase_pending.return_value = True
    with pytest.raises(RuntimeError):
        await sessions.start_requested_session(orch)
    orch.state_store.purchase_pending.return_value = False
    monkeypatch.setattr(sessions, "fetch_portfolio", AsyncMock(return_value=[]))
    orch.state_store.save_state_bundle.side_effect = ConnectionError
    with pytest.raises(ConnectionError):
        await sessions.start_requested_session(orch)
    assert orch.risk_manager.pending_loss == 3
    assert not orch._session_commands


@pytest.mark.asyncio
async def test_restore_contract_and_gate():
    from src.application.services.orchestrator.orchestrator_state_restore import restore_orchestrator_state

    orch = _orch()
    orch.state_store = RedisStateStore(url="redis://localhost")
    sessions.bind_account(orch, "demo")
    client = AsyncMock()
    orch.state_store._client = client
    client.get.return_value = "pending"
    assert await orch.state_store.purchase_pending("demo")
    client.get.return_value = None
    client.hgetall.return_value = {}
    row = {
        "contract_id": 123,
        "proposal_id": "test",
        "buy_price": 1,
        "payout": 1.8,
        "symbol": "R_10",
        "direction": "CALL",
        "stake": 1,
        "expiry_time": 60,
        "status": "OPEN",
    }
    snapshot = {"active_contracts": {"123": row}, "balance": 97, "risk": orch.risk_manager.get_state()}
    orch.state_store.load_snapshot = AsyncMock(return_value=snapshot)
    await restore_orchestrator_state(orch)
    assert orch.state.is_trading
    assert orch.risk_manager.active_contract_ids == [123]
    assert orch.state_mgr.state.realized_session_pnl == -3
    row["contract_id"] = 124
    with pytest.raises(ValueError):
        sessions.resume_snapshot(orch, snapshot)
    orch.risk_manager.initial_bankroll = 0
    with pytest.raises(ValueError):
        sessions.resume_snapshot(orch, snapshot)


@pytest.mark.asyncio
async def test_corrupt_account_fails_closed():
    store = RedisStateStore(url="redis://localhost")
    store.bind_account("A")
    client = AsyncMock()
    store._client = client
    client.get.return_value = "[]"
    with pytest.raises(ValueError):
        await store.load_snapshot()
