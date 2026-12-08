from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.application.services.orchestrator.settlement_logic import _release_reconciled_contract
from src.application.services.orchestrator.settlement_reconciliation import reconcile_after_ws_recovery


@pytest.mark.asyncio
async def test_reconciliation_respects_authoritative_settlement_arriving_during_audit():
    orch = MagicMock(config={})
    orch.state.active_contracts = {101: object(), 102: object()}
    orch.risk_manager.active_contract_ids = [101, 102]
    orch.risk_manager.contract_to_symbol = {}
    orch._settled_contract_ids = set()
    orch._save_full_state = AsyncMock()

    async def portfolio(*args, **kwargs):
        orch._settled_contract_ids.add(101)
        orch.state.active_contracts.pop(101)
        return []

    module = "src.application.services.orchestrator.settlement_reconciliation"
    with (
        patch(f"{module}.fetch_portfolio", AsyncMock(side_effect=portfolio)),
        patch(f"{module}.fetch_profit_table", AsyncMock(return_value=[])),
        patch(f"{module}.reconcile_single_contract", AsyncMock(return_value=False)),
    ):
        await reconcile_after_ws_recovery(orch)
    assert orch._reconciliation_contract_ids == {102}
    assert orch._reconciliation_pending
    _release_reconciled_contract(orch, 102)
    assert not orch._reconciliation_pending


@pytest.mark.asyncio
async def test_reconcile_after_ws_recovery_settles_offline_contract():
    orch = MagicMock()
    orch._reconciliation_pending = False
    orch.config = {
        "orchestrator": {
            "execution": {
                "settlement_reconcile_timeout_seconds": 5.0,
                "settlement_reconcile_profit_table_limit": 50,
            }
        }
    }
    orch.state.active_contracts = {101: MagicMock()}
    orch.risk_manager.active_contract_ids = [101]
    orch.risk_manager.contract_to_symbol = {101: "R_10"}
    orch.ws = AsyncMock()
    orch.logger = MagicMock()
    orch._save_full_state = AsyncMock()
    orch.state.finalize_contract = AsyncMock(return_value=MagicMock())

    with (
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.fetch_portfolio",
            new=AsyncMock(return_value=[]),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.reconcile_single_contract",
            new=AsyncMock(return_value=True),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.fetch_profit_table",
            new=AsyncMock(return_value=[]),
        ),
    ):
        result = await reconcile_after_ws_recovery(orch)

    assert result.settled_count == 1
    assert orch._reconciliation_pending is False
    orch._save_full_state.assert_awaited_once()


@pytest.mark.asyncio
async def test_reconcile_after_ws_recovery_late_settlement():
    orch = MagicMock()
    orch._reconciliation_pending = False
    orch.config = {
        "orchestrator": {
            "execution": {
                "settlement_reconcile_timeout_seconds": 5.0,
                "settlement_reconcile_profit_table_limit": 50,
            }
        }
    }
    orch.state.active_contracts = {}
    orch.risk_manager.active_contract_ids = []
    orch.risk_manager.contract_to_symbol = {202: "R_10"}
    orch.ws = AsyncMock()
    orch.logger = MagicMock()
    orch._save_full_state = AsyncMock()
    orch.state.finalize_contract = AsyncMock(return_value=None)

    row = {
        "contract_id": 202,
        "profit": -1.0,
        "contract_status": "lost",
        "symbol": "R_10",
    }
    with (
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.fetch_portfolio",
            new=AsyncMock(return_value=[]),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.reconcile_single_contract",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.fetch_profit_table",
            new=AsyncMock(return_value=[row]),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.process_late_settlement_from_payload",
            new=AsyncMock(),
        ) as late_mock,
    ):
        result = await reconcile_after_ws_recovery(orch)

    assert result.settled_count == 1
    late_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_reconcile_after_ws_recovery_processes_profit_row_without_active_contract():
    orch = MagicMock()
    orch._reconciliation_pending = False
    orch.config = {
        "orchestrator": {
            "execution": {
                "settlement_reconcile_timeout_seconds": 5.0,
                "settlement_reconcile_profit_table_limit": 50,
            }
        }
    }
    orch.state.active_contracts = {}
    orch.risk_manager.active_contract_ids = []
    orch.risk_manager.contract_to_symbol = {303: "R_10"}
    orch.ws = AsyncMock()
    orch.logger = MagicMock()
    orch._save_full_state = AsyncMock()
    orch.state.finalize_contract = AsyncMock(return_value=MagicMock())
    row = {"contract_id": 303, "profit": 1.0, "contract_status": "won", "symbol": "R_10"}
    with (
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.fetch_portfolio",
            new=AsyncMock(return_value=[]),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.reconcile_single_contract",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.fetch_profit_table",
            new=AsyncMock(return_value=[row]),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.process_late_settlement_from_payload",
            new=AsyncMock(),
        ) as settle_mock,
    ):
        result = await reconcile_after_ws_recovery(orch)
    assert result.settled_count == 1
    settle_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_reconcile_skips_open_portfolio_contracts():
    orch = MagicMock()
    orch._reconciliation_pending = False
    orch.config = {"orchestrator": {"execution": {}}}
    orch.state.active_contracts = {505: MagicMock()}
    orch.risk_manager.active_contract_ids = [505]
    orch.risk_manager.contract_to_symbol = {}
    orch.ws = AsyncMock()
    orch.logger = MagicMock()
    orch._save_full_state = AsyncMock()
    with (
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.fetch_portfolio",
            new=AsyncMock(return_value=[{"contract_id": 505}]),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.reconcile_single_contract",
            new=AsyncMock(),
        ) as reconcile_mock,
    ):
        result = await reconcile_after_ws_recovery(orch)
    reconcile_mock.assert_not_awaited()
    assert result.settled_count == 0


@pytest.mark.asyncio
async def test_reconcile_after_ws_recovery_active_guard():
    orch = MagicMock()
    orch._reconciliation_active = True
    result = await reconcile_after_ws_recovery(orch)
    assert result.settled_count == 0
    assert result.duration_ms == 0.0


@pytest.mark.asyncio
async def test_backfill_unconfirmed_contract_audits_none_and_happy_path():
    from src.application.services.orchestrator.settlement_backfill import backfill_unconfirmed_contract_audits

    orch_none = MagicMock()
    orch_none.market_writer = None
    assert await backfill_unconfirmed_contract_audits(orch_none) == 0

    orch = MagicMock()
    orch.anchor = "OTC_SSMI"
    orch.market_writer.fetch_unconfirmed_contract_profits = AsyncMock(return_value={777: None, 888: None})
    orch.ws = AsyncMock()
    orch.ws.send = AsyncMock(
        return_value={
            "profit_table": {
                "transactions": [
                    {
                        "contract_id": 777,
                        "profit": 0.95,
                        "sell_price": 1.95,
                        "buy_price": 1.0,
                        "contract_status": "won",
                        "symbol": "OTC_SSMI",
                    }
                ]
            }
        }
    )
    with patch(
        "src.application.services.orchestrator.settlement_audit.record_settlement_audit",
        new=AsyncMock(),
    ) as audit_mock:
        updated = await backfill_unconfirmed_contract_audits(orch, limit=10)
    assert updated == 1
    audit_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_missing_broker_result_keeps_pending_until_retry():
    """Saída do portfólio sem resultado ainda bloqueia uma nova entrada."""
    orch = MagicMock()
    orch.config = {}
    orch.state.active_contracts = {123: MagicMock()}
    orch.risk_manager.active_contract_ids = [123]
    orch.risk_manager.contract_to_symbol = {123: "R_10"}
    orch._save_full_state = AsyncMock()
    with (
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.fetch_portfolio",
            AsyncMock(return_value=[]),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.fetch_profit_table",
            AsyncMock(return_value=[]),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.reconcile_single_contract",
            AsyncMock(side_effect=[False, True]),
        ),
        patch(
            "src.application.services.orchestrator.settlement_reconciliation.backfill_unconfirmed_contract_audits",
            AsyncMock(),
        ),
    ):
        missing = await reconcile_after_ws_recovery(orch)
        assert missing.errors == ["pendentes_sem_confirmacao=[123]"]
        assert orch._reconciliation_pending is True
        assert 123 in orch.state.active_contracts
        confirmed = await reconcile_after_ws_recovery(orch)
    assert confirmed.settled_count == 1
    assert orch._reconciliation_pending is False
