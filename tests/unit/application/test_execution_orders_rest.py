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
