"""Contratos REST e WebSocket da API Deriv."""

from collections import deque

import pytest

from src.infrastructure.api.deriv_protocol import (
    DerivProtocolError,
    DerivRejectedError,
    admit_request,
    parse_balance,
    response_rows,
    validate_request,
    validate_response,
)
from src.infrastructure.handlers.history_fetch import candles_from_payload


@pytest.mark.parametrize(
    ("command", "payload", "response"),
    [
        ("buy", {}, None),
        ("buy", {}, {"msg_type": "proposal", "proposal": {}}),
        ("buy", {}, {"error": "incerto"}),
        ("buy", {}, {}),
        ("ticks_history", {"style": "candles"}, {"history": {}}),
    ],
)
def test_response_mismatch_is_a_protocol_error(command, payload, response):
    with pytest.raises(DerivProtocolError):
        validate_response(command, payload, response)


def test_valid_empty_collections_and_history_frames():
    assert response_rows({"portfolio": {"contracts": []}}, "portfolio", "contracts") == []
    assert validate_response("ticks_history", {}, {"history": {}}) == {"history": {}}
    assert validate_response("ticks_history", {"style": "candles"}, {"candles": []}) == {"candles": []}
    assert validate_response("ticks", {}, {"tick": {}}) == {"tick": {}}
    with pytest.raises(DerivProtocolError):
        response_rows({"portfolio": {"contracts": [None]}}, "portfolio", "contracts")


@pytest.mark.parametrize(
    ("field", "value"),
    [("underlying_symbol", "?"), ("currency", "usd"), ("amount", float("nan")), ("duration_unit", "x")],
)
def test_bad_proposal_requests_are_rejected(field, value):
    proposal = {
        "underlying_symbol": "R_10",
        "currency": "USD",
        "amount": 10.0,
        "duration": 5,
        "duration_unit": "m",
        "contract_type": "CALL",
    }
    validate_request("proposal", proposal)
    with pytest.raises(DerivProtocolError):
        validate_request("proposal", {**proposal, field: value})


def test_buy_requests_and_shared_rate_limit_families():
    validate_request("buy", {"price": 1})
    with pytest.raises(DerivProtocolError):
        validate_request("buy", {"price": 0})
    limits = {"proposal": deque(), "history": deque()}
    for command in ("proposal", "proposal_open_contract", "buy", "sell"):
        admit_request(limits, command, 10)
    admit_request(limits, "ticks_history", 10, {"end": "100000"})
    admit_request(limits, "ticks_history", 10, {"end": "latest"})
    assert len(limits["proposal"]) == 4
    assert len(limits["history"]) == 1


def test_candles_normalize_timestamp_and_preserve_unique_epochs():
    row = {"epoch": "1764000000", "open": "1", "close": "2", "low": "1", "high": "2"}
    assert len(candles_from_payload("R_10", [row, row])) == 1
    for invalid in (None, [{}], [{**row, "open": "NaN"}]):
        with pytest.raises(DerivProtocolError):
            candles_from_payload("R_10", invalid)


def test_balance_requires_finite_number():
    assert parse_balance({"balance": {"balance": "12.25"}}) == 12.25
    with pytest.raises(DerivRejectedError):
        parse_balance({"error": {"code": "Denied"}})
    for value in ("NaN", "bad"):
        with pytest.raises(DerivProtocolError):
            parse_balance({"balance": {"balance": value}})
