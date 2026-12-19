"""Verifica o bloqueio de compra entre processos e as precondicoes de envio."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator.execution_manager import ExecutionManager
from src.application.services.orchestrator.purchase_intent import PurchaseIntent, pending_purchase_blocks_cycle
from src.application.services.orchestrator.purchase_recovery_audit import recover_study_purchase
from src.domain.models.trade import TradeDirection
from src.infrastructure.handlers.trade_handler_errors import PurchaseOutcomeUnknownError, StaleProposalSessionError
from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence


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
async def test_reconcile_pending_checks_broker_and_releases_when_settled_or_absent(monkeypatch, caplog):
    mock_portfolio = AsyncMock(return_value=[{"contract_id": 25, "proposal_id": "original"}])
    mock_history = AsyncMock(return_value=[])
    module = "src.application.services.orchestrator.purchase_intent"
    monkeypatch.setattr(f"{module}.fetch_portfolio", mock_portfolio)
    monkeypatch.setattr(f"{module}.fetch_profit_table", mock_history)
    monkeypatch.setattr(f"{module}.time.time", lambda: 1000.0)
    client = SimpleNamespace(set=AsyncMock(return_value=True), delete=AsyncMock(return_value=1))
    intent = PurchaseIntent(SimpleNamespace(ws=object(), deriv_account_id="demo"), "R_10", 600, "PUT")
    assert await intent.reconcile_pending(client, None) is True
    assert await intent.reconcile_pending(client, json.dumps({"requested_at": 990})) is False
    mock_portfolio.assert_not_awaited()
    payload = json.dumps(
        {
            "requested_at": 900,
            "epoch": 300,
            "symbol": "R_10",
            "direction": "PUT",
            "stake": 80.87,
            "proposal": "original",
        }
    )
    assert await intent.reconcile_pending(client, payload) is False
    assert "25" in caplog.text
    mock_portfolio.return_value = []
    mock_history.return_value = [
        {"contract_id": 31, "shortcode": "PUT_R_10_100_900_1200", "purchase_time": 902, "buy_price": 80.87}
    ]
    assert await intent.reconcile_pending(client, payload) is True
    client.set.assert_awaited_once_with("aether:deriv:purchase-intent:demo:confirmed:R_10:300", "1", ex=900)
    client.delete.assert_awaited_once()
    assert not intent._matches_intent({"proposal_id": "original"}, json.loads(payload))
    assert not intent._matches_intent({"contract_id": 1, "shortcode": "CALL_R_25_1"}, json.loads(payload))
    assert not intent._matches_intent({"contract_id": 1, "shortcode": "CALL_R_10_1"}, json.loads(payload))
    mock_history.return_value = []
    assert await intent.reconcile_pending(client, payload) is True
    mock_portfolio.side_effect = TimeoutError
    assert await intent.reconcile_pending(client, payload) is False
    assert "auditoria de compra incerta falhou" in caplog.text


@pytest.mark.asyncio
async def test_study_intent_survives_restart_and_recovers_single_settled_match(monkeypatch):
    """A reserva guarda o estudo, e a recuperação verifica o Redis ao reiniciar."""
    module = "src.application.services.orchestrator.purchase_intent"
    lock = SimpleNamespace(acquire=AsyncMock(return_value=True), release=AsyncMock())
    client = SimpleNamespace(
        set=AsyncMock(return_value=True),
        get=AsyncMock(return_value=None),
        eval=AsyncMock(return_value=1),
        lock=MagicMock(return_value=lock),
    )
    ws = SimpleNamespace(is_running=True)
    running = SimpleNamespace(
        deriv_account_id="demo",
        ws=ws,
        market_ws=ws,
        stream=SimpleNamespace(is_synchronized=True),
        state=SimpleNamespace(active_contracts={}),
    )
    monkeypatch.setattr(f"{module}.get_redis_client", AsyncMock(return_value=client))
    monkeypatch.setattr(f"{module}.time.time", lambda: 900.0)
    original = PurchaseIntent(running, "R_10", 600, "PUT")
    await original.reserve("p1", 1, audit={"laya_study_id": "estudo"})
    payload = client.set.await_args.args[1]
    assert json.loads(payload)["audit"] == {"laya_study_id": "estudo"}
    client.get.return_value = payload
    monkeypatch.setattr(f"{module}.time.time", lambda: 1_230.0)
    monkeypatch.setattr(f"{module}.fetch_portfolio", AsyncMock(return_value=[]))
    recovered = AsyncMock(return_value=True)
    monkeypatch.setattr(f"{module}.recover_study_purchase", recovered)
    rows = [{"contract_id": 7, "proposal_id": "p1"}, {"contract_id": 8, "proposal_id": "p1"}]
    history = AsyncMock(return_value=rows)
    monkeypatch.setattr(f"{module}.fetch_profit_table", history)
    restarted = SimpleNamespace(deriv_account_id="demo", ws=ws)
    assert await pending_purchase_blocks_cycle(restarted) is True
    recovered.assert_not_awaited()
    history.return_value = rows[:1]
    recovered.return_value = False
    assert await pending_purchase_blocks_cycle(restarted) is True
    recovered.reset_mock()
    recovered.return_value = True
    assert await pending_purchase_blocks_cycle(restarted) is False
    recovered.assert_awaited_once_with(restarted, json.loads(payload), rows[0])
    client.eval.assert_awaited_once()
    assert client.eval.await_args.args[1:] == (1, "aether:deriv:purchase-intent:demo", payload)
    assert lock.release.await_count == 3
    client.eval.reset_mock()
    await original.release()
    assert client.eval.await_args.args[1:] == (1, original.key, payload)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("account", "online", "reservation", "lock_available", "blocked"),
    [
        ("", True, None, True, True),
        ("demo", True, None, True, False),
        ("demo", False, "reserva", True, True),
        ("demo", True, "reserva", False, True),
        ("demo", True, OSError("redis"), True, True),
    ],
)
async def test_pending_purchase_guard_handles_account_and_redis_failures(
    monkeypatch, account, online, reservation, lock_available, blocked
):
    """Mantém o bloqueio quando a existência da reserva não pode ser resolvida."""
    lock = SimpleNamespace(acquire=AsyncMock(return_value=lock_available))
    get = (
        AsyncMock(side_effect=reservation)
        if isinstance(reservation, Exception)
        else AsyncMock(return_value=reservation)
    )
    client = SimpleNamespace(get=get, lock=MagicMock(return_value=lock))
    monkeypatch.setattr(
        "src.application.services.orchestrator.purchase_intent.get_redis_client", AsyncMock(return_value=client)
    )
    orch = SimpleNamespace(
        deriv_account_id=account, ws=SimpleNamespace(is_running=online), _laya_intent_check_pending=True
    )
    assert await pending_purchase_blocks_cycle(orch) is blocked


@pytest.mark.asyncio
async def test_missing_study_purchase_waits_for_expiry_and_compare_and_delete(monkeypatch):
    """Uma ausência recente ou reserva substituída mantém o bloqueio da conta."""
    module = "src.application.services.orchestrator.purchase_intent"
    monkeypatch.setattr(f"{module}.fetch_portfolio", AsyncMock(return_value=[]))
    monkeypatch.setattr(f"{module}.fetch_profit_table", AsyncMock(return_value=[]))
    clock = MagicMock(return_value=1_229.0)
    monkeypatch.setattr(f"{module}.time.time", clock)
    intent = PurchaseIntent(SimpleNamespace(deriv_account_id="demo", ws=object()), "R_10", 600, "PUT")
    payload = json.dumps({"requested_at": 900, "audit": {"laya_study_id": "estudo"}})
    client = SimpleNamespace(eval=AsyncMock(return_value=0))
    assert not await intent.reconcile_pending(client, payload)
    client.eval.assert_not_awaited()
    clock.return_value = 1_230.0
    assert not await intent.reconcile_pending(client, payload)
    client.eval.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("official", "history", "settled", "writer"),
    [
        (None, {"contract_id": 7}, False, None),
        ({"contract_id": 7, "status": "open"}, {"contract_id": 7}, False, None),
        (None, {"contract_id": 7, "profit": -1}, False, None),
        (None, {"contract_id": 7, "profit": -1}, True, None),
    ],
)
async def test_study_recovery_stays_pending_without_complete_durable_outcome(
    monkeypatch, official, history, settled, writer
):
    """Exige desfecho confirmado, persistência financeira e auditoria disponível."""
    module = "src.application.services.orchestrator.purchase_recovery_audit"
    monkeypatch.setattr(f"{module}.fetch_open_contract", AsyncMock(return_value=official))
    monkeypatch.setattr(f"{module}.register_confirmed_contract", AsyncMock())
    monkeypatch.setattr(f"{module}.process_late_settlement_from_payload", AsyncMock())
    monkeypatch.setattr(f"{module}.settlement_seen", lambda _: {7} if settled else set())
    orch = SimpleNamespace(ws=object(), market_writer=writer)
    intent = {
        "symbol": "R_10",
        "epoch": 600,
        "proposal": "p1",
        "direction": "PUT",
        "stake": 1,
        "audit": {"laya_study_id": "estudo"},
    }
    assert not await recover_study_purchase(orch, intent, history)


@pytest.mark.asyncio
@pytest.mark.parametrize("period", [None, 60, 300])
async def test_study_recovery_retries_audit_without_applying_profit_twice(monkeypatch, period):
    """Mantém a mesma atribuição e reaplica apenas a escrita de auditoria."""
    module = "src.application.services.orchestrator.purchase_recovery_audit"
    saved = AsyncMock(side_effect=[OSError("banco indisponível"), None])
    orch = SimpleNamespace(ws=object(), market_writer=SimpleNamespace(persist_contract_audit=saved))
    official = {
        "contract_id": 7,
        "is_sold": 1,
        "status": "lost",
        "profit": -1,
        "entry_spot": "100",
        "exit_spot": "100",
        "date_start": 903,
        "date_expiry": 1_203,
    }
    monkeypatch.setattr(f"{module}.fetch_open_contract", AsyncMock(return_value=official))
    register = AsyncMock()
    seen = set()

    async def settle(_, payload):
        seen.add(payload["contract_id"])

    process = AsyncMock(side_effect=settle)
    record = MagicMock()
    monkeypatch.setattr(f"{module}.register_confirmed_contract", register)
    monkeypatch.setattr(f"{module}.process_late_settlement_from_payload", process)
    monkeypatch.setattr(f"{module}.settlement_seen", lambda _: seen)
    monkeypatch.setattr(f"{module}.record_study_cycle", record)
    intent = {
        "symbol": "R_10",
        "epoch": 600,
        "proposal": "p1",
        "direction": "PUT",
        "stake": 1,
        "audit": {"laya_study_id": "estudo", "laya_score_call": 0.28, "laya_score_put": 0.72},
    }
    if period is not None:
        intent.update(
            cycle_closed_at=600 + period, laya_signal_period_seconds=period, laya_contract_duration_seconds=period
        )
    with pytest.raises(OSError, match="banco indisponível"):
        await recover_study_purchase(orch, intent, {"contract_id": 7})
    assert await recover_study_purchase(orch, intent, {"contract_id": 7})
    register.assert_awaited_once()
    process.assert_awaited_once()
    assert saved.await_count == 2
    row = saved.await_args.args[0]
    assert (row["direction"], row["profit"], row["entry_tick"], row["exit_tick"]) == ("PUT", -1, 100, 100)
    assert (row["laya_score_call"], row["laya_score_put"], row["laya_study_id"]) == (0.28, 0.72, "estudo")
    if period is None:
        record.assert_not_called()
    else:
        record.assert_called_once_with(
            orch,
            600 + period,
            "filled",
            7,
            recovered=True,
            study_id="estudo",
            signal_period_seconds=period,
            duration_seconds=period,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("ambiguous", [False, True])
async def test_executor_requotes_stale_proposal_and_persists_contract_before_unlock(monkeypatch, ambiguous):
    orch = MagicMock()
    orch.market_ws = object()
    orch.config = {"laya": {"execution_mode": "demo_probe", "entry_window_seconds": 15}}
    orch._laya_study_logged_epoch = 0
    orch.deriv_account_id = "DOT1"
    orch.trading_transport = "ws"
    orch.business_instrumentor = None
    orch.risk_manager.contract_to_symbol = {}
    candle_epoch = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: candle_epoch + 313)
    contract = SimpleNamespace(contract_id=42, buy_price=1.0, payout=1.8, entry_spot=None)
    order_result = PurchaseOutcomeUnknownError("timeout") if ambiguous else contract
    confirmation = AsyncMock()

    async def buy(_, __, stake, *, params):
        assert params["_laya_window"].remaining(candle_epoch + 313) == 2.0
        assert stake == 1.0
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
        model_version="laya@rev",
        signal_signature="sinal",
    )
    evidence = LayaStudyEvidence("estudo", "DOT1", "laya@rev", "demo_probe")
    executor = ExecutionManager(orch)
    if ambiguous:
        with pytest.raises(PurchaseOutcomeUnknownError):
            await executor.execute_laya_order(decision, 1, candle_epoch, evidence=evidence)
        persist.assert_not_awaited()
        confirmation.assert_not_awaited()
        assert orch._laya_intent_check_pending
    else:
        assert await executor.execute_laya_order(decision, 1, candle_epoch, evidence=evidence)
        persist.assert_awaited_once_with(orch, raise_on_timeout=True)
        confirmation.assert_awaited_once()
    assert orch.trade_handler.buy_with_parameters.await_count == 2
