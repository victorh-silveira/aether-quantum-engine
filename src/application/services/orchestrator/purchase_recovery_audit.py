"""Registra a liquidação de compra Laya recuperada sem ACK."""

from typing import Any

from src.application.services.orchestrator.execution_contract_registration import register_confirmed_contract
from src.application.services.orchestrator.laya_study_cycle import record_study_cycle
from src.application.services.orchestrator.settlement_backfill import (
    fetch_open_contract,
    profit_row_is_complete,
    settlement_payload_from_profit_row,
)
from src.application.services.orchestrator.settlement_helpers import confirmed_contract_outcome, settlement_seen
from src.application.services.orchestrator.settlement_logic import process_late_settlement_from_payload
from src.domain.models.trade import Contract, TradeDirection, TradeStatus
from src.infrastructure.market.contract_audit import settlement_audit_row


def _study_frontier(intent: dict[str, Any], metadata: dict[str, Any]) -> tuple[int, int, int] | None:
    """Reconstrói a fronteira quando intenção e metadados concordam."""
    period = intent.get("laya_signal_period_seconds", metadata.get("laya_signal_period_seconds"))
    duration = intent.get("laya_contract_duration_seconds", metadata.get("laya_contract_duration_seconds"))
    if type(period) is not int or period <= 0 or type(duration) is not int or duration <= 0:
        return None
    if (
        metadata.get("laya_signal_period_seconds", period) != period
        or metadata.get("laya_contract_duration_seconds", duration) != duration
    ):
        return None
    expected = int(intent["epoch"]) + period
    if intent.get("cycle_closed_at", expected) != expected:
        return None
    return expected, period, duration


async def recover_study_purchase(orch: Any, intent: dict[str, Any], row: dict[str, Any]) -> bool:
    """Preserva a identidade do sinal e aplica o P&L pelo processador idempotente."""
    contract_id = int(row["contract_id"])
    official = await fetch_open_contract(orch.ws, contract_id, timeout=5, subscribe=False)
    if official is None:
        if not profit_row_is_complete(row):
            return False
        official = settlement_payload_from_profit_row(contract_id, row)["proposal_open_contract"]
    elif not confirmed_contract_outcome(official):
        return False
    symbol = str(intent["symbol"])
    direction = TradeDirection(intent["direction"])
    metadata = intent["audit"]
    purchase = {**row, **official, **metadata}
    frontier = _study_frontier(intent, metadata)
    if frontier is not None:
        _, period, duration = frontier
        purchase.update(laya_signal_period_seconds=period, laya_contract_duration_seconds=duration)
    purchase["contract_id"] = contract_id
    purchase["contract_type"] = direction.value
    purchase["proposal_id"] = intent["proposal"]
    stake = float(purchase.get("buy_price") or intent["stake"])
    purchase["buy_price"] = stake
    if contract_id not in settlement_seen(orch):
        contract = Contract(
            contract_id=contract_id,
            proposal_id=intent["proposal"],
            status=TradeStatus.OPEN,
            buy_price=stake,
            payout=float(purchase.get("payout") or metadata.get("quote_payout") or 0.0),
            symbol=symbol,
            direction=direction,
            stake=stake,
            expiry_time=int(purchase.get("date_expiry") or 0),
        )
        await register_confirmed_contract(orch, contract, symbol, stake)
        await process_late_settlement_from_payload(orch, purchase)
        if contract_id not in settlement_seen(orch):
            return False
    writer = getattr(orch, "market_writer", None)
    if writer is None:
        return False
    audit_row = settlement_audit_row(purchase, symbol=symbol, mode="demo", direction=direction.value)
    await writer.persist_contract_audit(audit_row)
    if frontier is not None:
        closed_at, period, duration = frontier
        record_study_cycle(
            orch,
            closed_at,
            "filled",
            contract_id,
            recovered=True,
            study_id=metadata.get("laya_study_id"),
            signal_period_seconds=period,
            duration_seconds=duration,
        )
    return True
