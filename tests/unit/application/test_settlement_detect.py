from types import SimpleNamespace

import pytest

from src.application.services.orchestrator.settlement_helpers import (
    confirmed_contract_outcome,
    contract_payload_is_settled,
)
from src.application.services.orchestrator.settlement_logic import (
    process_contract_settlement,
    process_late_settlement_from_payload,
)


def test_contract_payload_is_settled_flags():
    assert contract_payload_is_settled({"is_settled": 1}) is True
    assert contract_payload_is_settled({"is_expired": 1}) is True
    assert contract_payload_is_settled({"status": "won"}) is True
    assert contract_payload_is_settled({"status": "open"}) is False
    assert contract_payload_is_settled({"status": "LOST"}) is True
    assert contract_payload_is_settled({"status": "EXPIRED"}) is True


def test_contract_payload_is_settled_rejects_open_with_is_settled_flag():
    assert contract_payload_is_settled({"is_settled": 1, "status": "open", "profit": -5.85}) is False
    assert contract_payload_is_settled({"is_settled": 1, "status": "ACTIVE"}) is False


def test_confirmation_requires_final_state_and_pnl():
    assert not confirmed_contract_outcome({"is_expired": 1, "profit": 0})
    assert not confirmed_contract_outcome({"is_settled": 1, "status": "open", "profit": 0})
    assert not confirmed_contract_outcome({"is_sold": 1})
    assert confirmed_contract_outcome({"is_sold": 1, "profit": 0})


@pytest.mark.asyncio
async def test_confirmed_result_without_contract_id_has_no_side_effects():
    result = {"status": "WON", "profit": 1.0}
    await process_contract_settlement(SimpleNamespace(), {"proposal_open_contract": result})
    await process_late_settlement_from_payload(SimpleNamespace(), result)
