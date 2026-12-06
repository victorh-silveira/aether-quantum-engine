from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator.execution_orders import _aligned_m5_duration, place_order
from src.domain.models.trade import Contract, TradeDirection, TradeStatus


@pytest.mark.asyncio
async def test_place_order_rest_transport_schedules_settlement():
    orch = MagicMock()
    orch._active_cycle_id = 1
    orch.trading_transport = "rest"
    orch.deriv_account_id = "DOT1"
    orch.state.balance = 100.0
    orch.config = {
        "risk_management": {"params": {"stake_min": 0.35, "duration": 2, "duration_unit": "m"}},
        "orchestrator": {"execution": {"settlement_request_timeout_seconds": 5.0}},
    }
    orch.risk_manager.contract_to_symbol = {}
    orch.auth.rest_client.return_value.list_accounts = AsyncMock(
        return_value=[MagicMock(account_id="DOT1", balance=99.65)]
    )
    contract = Contract(
        contract_id=5,
        proposal_id="t",
        status=TradeStatus.OPEN,
        buy_price=0.35,
        payout=0.66,
        symbol="R_10",
        direction=TradeDirection.CALL,
        stake=0.35,
        expiry_time=10,
        longcode="x",
    )
    orch.trade_handler.buy_with_parameters = AsyncMock(return_value=contract)
    executor = MagicMock()
    executor.orch = orch
    assert await place_order(executor, "R_10", TradeDirection.CALL, 0.35) is contract
    orch.auth.rest_client.assert_not_called()
    assert orch.state.balance == 100.0


def test_aligned_m5_duration_trims_late_entry_to_candle_boundary():
    assert _aligned_m5_duration(5, 1_700_000_000, now=1_700_000_309.4) == (290, "s")
    assert _aligned_m5_duration(5, 1_700_000_000, now=1_700_000_300.0) == (5, "m")
    assert _aligned_m5_duration(5, 1_700_000_000, now=1_700_000_590.0) == (5, "m")
    assert _aligned_m5_duration(5, None, now=1_700_000_309.0) == (5, "m")
    assert _aligned_m5_duration(15, 1_700_000_000, now=1_700_000_309.0) == (15, "m")


@pytest.mark.asyncio
async def test_pending_exec_spot_logs_when_open_contract_arrives():
    from src.application.services.orchestrator.settlement_logic import process_contract_settlement

    orch = MagicMock()
    orch._active_cycle_id = 1
    orch.trading_transport = "rest"
    orch.state.balance = 100.0
    orch.config = {"risk_management": {"params": {"stake_min": 0.35, "duration": 5, "duration_unit": "m"}}}
    orch.risk_manager.contract_to_symbol = {}
    contract = Contract(
        contract_id=77,
        proposal_id="p77",
        status=TradeStatus.OPEN,
        buy_price=1.0,
        payout=1.78,
        symbol="R_10",
        direction=TradeDirection.CALL,
        stake=1.0,
        expiry_time=600,
        longcode="x",
    )
    orch.trade_handler.buy_with_parameters = AsyncMock(return_value=contract)
    executor = MagicMock(orch=orch)
    await place_order(executor, "R_10", TradeDirection.CALL, 1.0, metrics={"candle_close": 4900.0})
    await process_contract_settlement(orch, {"proposal_open_contract": {"contract_id": 77}})
    assert 77 in orch._pending_exec_spot
    await process_contract_settlement(orch, {"proposal_open_contract": {"contract_id": 77, "entry_spot": 4900.25}})
    assert 77 not in orch._pending_exec_spot
    orch.logger.info.assert_any_call(
        "EXEC_SPOT | %s %s | close_t=%.4f | entry_spot=%.4f | diff=%+.4f", "R_10", "CALL", 4900.0, 4900.25, 0.25
    )

    from src.application.services.orchestrator.orchestrator_settlement_queue import enqueue_contract_settlement

    orch._pending_exec_spot[88] = ("R_10", "PUT", 4910.0)
    await enqueue_contract_settlement(orch, {})
    await enqueue_contract_settlement(orch, {"proposal_open_contract": {"contract_id": 88, "entry_spot": 4909.5}})
    assert 88 not in orch._pending_exec_spot


@pytest.mark.asyncio
async def test_place_order_returns_none_on_spot_slippage_veto():
    from src.domain.risk.risk_manager import RiskManager
    from src.infrastructure.handlers.trade_handler_errors import SpotSlippageVetoError

    orch = MagicMock()
    orch.config = {
        "orchestrator": {"execution": {"max_adverse_spot_slippage_atr": 0.1}},
        "risk_management": {"params": {"stake_min": 1.0, "duration": 5, "duration_unit": "m"}},
    }
    orch.risk_manager = RiskManager()
    orch.trade_handler.buy_with_parameters = AsyncMock(
        side_effect=SpotSlippageVetoError("spot_slippage(0.15ATR>0.10ATR)")
    )
    executor = MagicMock(orch=orch)
    res = await place_order(
        executor,
        "R_10",
        TradeDirection.PUT,
        10.0,
        metrics={"laya_probability": 0.57, "candle_close": 4976.6, "atr_14": 2.5},
    )
    assert res is None
    guard = orch.trade_handler.buy_with_parameters.await_args.kwargs["params"]["_laya_spot_guard"]
    assert guard == {"candle_close": 4976.6, "atr_14": 2.5, "max_slip_atr": 0.1}


@pytest.mark.asyncio
async def test_place_order_logs_exec_spot_with_candle_close(caplog):
    from types import SimpleNamespace

    from src.domain.risk.risk_manager import RiskManager

    contract = Contract(
        contract_id=999,
        proposal_id="p1",
        status=TradeStatus.OPEN,
        symbol="RB200",
        direction=TradeDirection.CALL,
        buy_price=10.0,
        payout=19.53,
        stake=10.0,
        expiry_time=1794000300,
        entry_spot=100.25,
    )
    inst = MagicMock()
    orch = SimpleNamespace(
        _active_cycle_id=1,
        _last_atr_14=2.5,
        config={"orchestrator": {"execution": {}}, "risk_management": {"params": {"stake_min": 1.0}}},
        risk_manager=RiskManager(),
        trade_handler=SimpleNamespace(buy_with_parameters=AsyncMock(return_value=contract)),
        ws=SimpleNamespace(send=AsyncMock(return_value={"proposal_open_contract": {"status": "open"}})),
        trading_transport="ws",
        business_instrumentor=inst,
    )
    executor = SimpleNamespace(orch=orch)
    with caplog.at_level("INFO", logger="AETH"):
        placed = await place_order(
            executor,
            "RB200",
            TradeDirection.CALL,
            10.0,
            metrics={"candle_close": 100.20, "laya_probability": 0.65},
        )
    assert placed is contract
    inst.track_contract_probability.assert_called_once_with(999, 0.65)
    inst.runtime.record_spot_slippage.assert_called_once()
    assert "EXEC_SPOT | RB200 CALL | close_t=100.2000 | entry_spot=100.2500 | diff=+0.0500" in caplog.text
