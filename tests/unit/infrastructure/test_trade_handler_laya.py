"""Testes unitarios completos para TradeHandler e submodulos de proposta/compra."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.domain.models.trade import TradeDirection, TradeStatus
from src.infrastructure.api.deriv_protocol import DerivRateLimitError
from src.infrastructure.handlers.trade_handler import TradeHandler
from src.infrastructure.handlers.trade_handler_buy_recovery import recover_unknown_contract_proposal
from src.infrastructure.handlers.trade_handler_errors import PurchaseOutcomeUnknownError, StaleProposalSessionError
from src.infrastructure.handlers.trade_handler_proposal_quote import (
    contract_profit_rate,
    fetch_proposal_snapshot,
    resolve_order_proposal,
)
from src.infrastructure.handlers.trade_handler_purchase_audit import record_purchase_audit
from src.infrastructure.handlers.trade_handler_quote_guard import validate_quote_guard_params
from src.infrastructure.handlers.trade_handler_requests import (
    _contract_duration_seconds,
    await_current_signal_candle,
    build_proposal_request,
    require_current_signal_candle,
    resolve_api_contract_type,
)


def _handler(ws=None, auth=None, market_writer=None):
    ws = ws or MagicMock(request_timeout=10, send=AsyncMock())
    cfg = {
        "trading": {"mode": "demo"},
        "risk_management": {"params": {"duration": 5, "duration_unit": "m", "stake_min": 1.0}},
        "orchestrator": {"execution": {"require_quote_edge": False}},
    }
    return TradeHandler(ws, cfg, auth=auth, market_writer=market_writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["stale", "rejected", "unknown", "timeout", "invalid_buy", "invalid_id", "limited"])
async def test_purchase_intent_spans_broker_confirmation(outcome):
    handler = _handler()
    handler.ws.generation = 1
    proposal = {"proposal": {"id": "p1", "ask_price": 10, "payout": 18}}
    response = {
        "stale": {},
        "rejected": {"error": {"message": "recusada"}},
        "unknown": {},
        "timeout": TimeoutError(),
        "invalid_buy": {"buy": None},
        "invalid_id": {"buy": {"contract_id": "invalid"}},
        "limited": DerivRateLimitError(),
    }[outcome]
    handler.ws.send.side_effect = [proposal, response]

    async def reserve(proposal_id, stake):
        assert (proposal_id, stake) == ("p1", 10)
        if outcome == "stale":
            handler.ws.generation += 1

    intent = SimpleNamespace(reserve=AsyncMock(side_effect=reserve), ensure_ready=MagicMock(), release=AsyncMock())
    error = {
        "stale": StaleProposalSessionError,
        "rejected": RuntimeError,
        "unknown": PurchaseOutcomeUnknownError,
        "timeout": PurchaseOutcomeUnknownError,
        "invalid_buy": PurchaseOutcomeUnknownError,
        "invalid_id": PurchaseOutcomeUnknownError,
        "limited": DerivRateLimitError,
    }[outcome]
    with pytest.raises(error):
        await handler.buy_with_parameters("R_10", TradeDirection.CALL, 10, params={"_purchase_intent": intent})
    assert handler.ws.send.await_count == (1 if outcome == "stale" else 2)
    assert intent.release.await_count == int(outcome in {"stale", "rejected", "limited"})


@pytest.mark.asyncio
async def test_final_proposal_requires_broker_price():
    handler = _handler()
    handler.ws.send.return_value = {"proposal": {"id": "p1", "payout": 18}}
    with pytest.raises(RuntimeError, match="preco invalido"):
        await handler.buy_with_parameters("R_10", TradeDirection.CALL, 10)
    handler.ws.send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("proposal_payout", [None, 10])
async def test_non_laya_purchase_does_not_cache_missing_or_invalid_quote_rate(proposal_payout):
    """Conserva o contrato genérico quando a taxa da proposta não é utilizável."""
    handler = _handler()
    handler.ws.send.side_effect = [
        {"proposal": {"id": "p", "ask_price": 10, "payout": proposal_payout}},
        {"buy": {"contract_id": 7, "buy_price": 10, "payout": 18}},
    ]
    result = await handler.buy_with_parameters("R_10", TradeDirection.CALL, 10)
    assert result.contract_id == 7
    assert handler.latest_payout_rate is None


@pytest.mark.asyncio
async def test_rate_limit_without_intent_preserves_broker_error():
    """Propaga limite de uso do broker sem possuir reserva para liberar."""
    handler = _handler()
    handler.ws.send.side_effect = [
        {"proposal": {"id": "p", "ask_price": 10, "payout": 18}},
        DerivRateLimitError(),
    ]
    with pytest.raises(DerivRateLimitError):
        await handler.buy_with_parameters("R_10", TradeDirection.CALL, 10)


def test_requests_and_duration_and_quote_guard_helpers():
    assert resolve_api_contract_type(TradeDirection.CALL, {}) == "CALL"
    assert resolve_api_contract_type(TradeDirection.PUT, {}) == "PUT"

    req = build_proposal_request("R_10", TradeDirection.CALL, 5.0, {"duration": 1, "duration_unit": "m"})
    assert req["contract_type"] == "CALL" and req["duration"] == 1 and req["duration_unit"] == "m"

    assert _contract_duration_seconds({"duration": 5, "duration_unit": "m"}) == 300
    assert _contract_duration_seconds({"duration": 10, "duration_unit": "s"}) == 10
    assert _contract_duration_seconds({"duration": 5, "duration_unit": "t"}) == 10
    assert _contract_duration_seconds({"duration": 1, "duration_unit": "d"}) == 86400
    assert _contract_duration_seconds({"duration": 2, "duration_unit": "x"}) == 120

    require_current_signal_candle({})
    with pytest.raises(RuntimeError, match="Periodo do sinal invalido"):
        require_current_signal_candle({"_signal_candle_epoch": 1, "_indicator_period_seconds": 59})
    with patch("src.infrastructure.handlers.trade_handler_requests.time.time", return_value=1764000010.0):
        expected = (1764000010 // 300) * 300 - 300
        require_current_signal_candle({"_signal_candle_epoch": expected, "_indicator_period_seconds": 300})
        expected_m1 = (1764000010 // 60) * 60 - 60
        require_current_signal_candle({"_signal_candle_epoch": expected_m1, "_indicator_period_seconds": 60})
        with pytest.raises(RuntimeError, match="Sinal expirou"):
            require_current_signal_candle({"_signal_candle_epoch": expected - 300, "_indicator_period_seconds": 300})

    validate_quote_guard_params({"_indicator_demo_pilot": True, "_indicator_model_version": "pullback-1-fixed"}, {})
    validate_quote_guard_params({}, {"require_quote_edge": False})
    with pytest.raises(RuntimeError, match="sem probabilidade valida"):
        validate_quote_guard_params({}, {"require_quote_edge": True})
    with pytest.raises(RuntimeError, match="sem probabilidade valida"):
        validate_quote_guard_params({"_quote_guard_side_probability": "bad"}, {})
    with pytest.raises(RuntimeError, match="sem probabilidade valida"):
        validate_quote_guard_params({"_quote_guard_side_probability": 1.5}, {})
    validate_quote_guard_params({"_quote_guard_side_probability": 0.75}, {})


@pytest.mark.asyncio
async def test_proposal_quote_and_buy_recovery_and_audit():
    assert contract_profit_rate(19.5, 10.0) == pytest.approx(0.95)
    assert contract_profit_rate(5.0, 10.0) is None

    h = _handler()
    h.ws.send = AsyncMock(return_value={"proposal": {"id": "p1", "ask_price": 10.0, "payout": 19.5}})
    assert await h.fetch_proposal_payout("R_10", TradeDirection.CALL, 10.0) == pytest.approx(0.95)
    assert (await h.fetch_proposal_snapshot("R_10", TradeDirection.CALL, 10.0))["proposal_id"] == "p1"

    h.ws.send = AsyncMock(return_value={"proposal": {"id": "p2", "ask_price": 10.0, "payout": 9.0}})
    assert await fetch_proposal_snapshot(h, "R_10", TradeDirection.CALL, 10.0) is None
    h.ws.send = AsyncMock(return_value={"proposal": "not-a-dict"})
    assert await fetch_proposal_snapshot(h, "R_10", TradeDirection.CALL, 10.0) is None
    h.ws.send = AsyncMock(return_value={"error": {"message": "bad"}})
    assert await fetch_proposal_snapshot(h, "R_10", TradeDirection.CALL, 10.0) is None
    h.ws.send = AsyncMock(side_effect=RuntimeError("boom"))
    assert await fetch_proposal_snapshot(h, "R_10", TradeDirection.CALL, 10.0) is None

    h.ws.send = AsyncMock(return_value={"error": {"message": "bad", "code": "E1"}})
    with pytest.raises(RuntimeError, match="Erro na proposta"):
        await resolve_order_proposal(h, "R_10", TradeDirection.CALL, 10.0, {}, {"proposal": 1}, 5)

    # Buy recovery
    ws = MagicMock(send=AsyncMock(return_value={"buy": {"contract_id": 77}}))
    with patch("src.infrastructure.handlers.trade_handler_buy_recovery.time.time", return_value=1764000010.0):
        expected = (1764000010 // 300) * 300 - 300
        retry, used = await recover_unknown_contract_proposal(
            ws,
            {"error": {"message": "Unknown contract proposal"}},
            {"proposal": 1, "amount": 10.0},
            10.0,
            timeout=5,
            enabled=True,
            expected_candle_epoch=expected,
            logger=logging.getLogger("AETH"),
        )
        assert used is True and retry["buy"]["contract_id"] == 77
        with pytest.raises(RuntimeError, match="sinal expirou"):
            await recover_unknown_contract_proposal(
                ws,
                {"error": {"message": "Unknown contract proposal"}},
                {"proposal": 1},
                10.0,
                timeout=5,
                enabled=True,
                expected_candle_epoch=expected - 300,
                logger=logging.getLogger("AETH"),
            )

    # Purchase audit
    await record_purchase_audit(None, logging.getLogger("AETH"), {}, {}, "R_10", "CALL", 1, 2)
    bad_writer = SimpleNamespace(enqueue_contract_audit=AsyncMock(side_effect=RuntimeError("db down")))
    await record_purchase_audit(bad_writer, logging.getLogger("AETH"), {}, {"contract_id": 1}, "R_10", "CALL", 1, 2)


@pytest.mark.asyncio
async def test_trade_handler_ws_and_rest_buy_paths():
    writer = SimpleNamespace(enqueue_contract_audit=AsyncMock())
    h = _handler(market_writer=writer)
    h.schedule_profit_table_audit(MagicMock())

    # Compra WS feliz
    h.ws.send = AsyncMock(
        side_effect=[
            {"proposal": {"id": "p1", "ask_price": 10.0, "payout": 19.5}},
            {"buy": {"contract_id": 123, "buy_price": 10.0, "payout": 19.5}},
        ]
    )
    c = await h.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)
    assert c.contract_id == 123 and c.status == TradeStatus.OPEN

    # Compra com fallback direct_parameters=True
    with patch(
        "src.infrastructure.handlers.trade_handler.recover_unknown_contract_proposal",
        new=AsyncMock(return_value=({"buy": {"contract_id": 124, "buy_price": 10.0, "payout": 19.5}}, True)),
    ):
        h.ws.send = AsyncMock(
            side_effect=[
                {"proposal": {"id": "p1", "ask_price": 10.0, "payout": 19.5}},
                {"error": {"message": "Unknown contract proposal"}},
            ]
        )
        c_fb = await h.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)
        assert c_fb.proposal_id == "direct_parameters"

    # Timeout na compra levanta PurchaseOutcomeUnknownError
    h.ws.send = AsyncMock(
        side_effect=[
            {"proposal": {"id": "p1", "ask_price": 10.0, "payout": 19.5}},
            TimeoutError("timeout"),
        ]
    )
    with pytest.raises(PurchaseOutcomeUnknownError):
        await h.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)

    # Erros de ask_price / payout / buy error / buy sem contrato
    h.ws.send = AsyncMock(return_value={"proposal": {"id": "p1", "ask_price": -1.0, "payout": 19.5}})
    with pytest.raises(RuntimeError, match="sem preco valido"):
        await h.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)

    h.ws.send = AsyncMock(return_value={"proposal": {"id": "p1", "ask_price": 10.0, "payout": -5.0}})
    with pytest.raises(RuntimeError, match="sem payout valido"):
        await h.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)

    h.ws.send = AsyncMock(
        side_effect=[
            {"proposal": {"id": "p1", "ask_price": 10.0, "payout": 19.5}},
            {"error": {"message": "Insufficient balance"}},
        ]
    )
    with pytest.raises(RuntimeError, match="Insufficient balance"):
        await h.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)

    h.ws.send = AsyncMock(
        side_effect=[
            {"proposal": {"id": "p1", "ask_price": 10.0, "payout": 19.5}},
            {"buy": "bad"},
        ]
    )
    with pytest.raises(RuntimeError, match="resposta sem contrato"):
        await h.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)

    # REST bulk purchase paths
    h.trading_transport = "rest"
    with pytest.raises(RuntimeError, match="exige AuthManager"):
        await h.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)
    with pytest.raises(RuntimeError, match="REST sem cotacao"):
        await h.buy_with_parameters("R_10", TradeDirection.CALL, 10.0, {"_quote_guard_side_probability": 0.6})

    auth = MagicMock(mode="demo", account_id_override="VRTC1")
    auth.get_pat.return_value = ""
    h_rest = _handler(auth=auth)
    h_rest.trading_transport = "rest"
    with pytest.raises(RuntimeError, match="AETHER_DERIV_PAT ausente"):
        await h_rest.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)

    auth.get_pat.return_value = "pat_ok"
    auth.account_id_override = ""
    with pytest.raises(RuntimeError, match="deriv_account_id ausente"):
        await h_rest.buy_with_parameters("R_10", TradeDirection.CALL, 10.0)

    auth.account_id_override = "VRTC1"
    rest_client = MagicMock(
        bulk_purchase=AsyncMock(return_value={"contract_id": 555, "buy_price": 10.0, "payout": 19.5})
    )
    auth.rest_client.return_value = rest_client
    c_rest = await h_rest.buy_with_parameters("R_10", TradeDirection.PUT, 10.0)
    assert c_rest.contract_id == 555


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("offset", "after_wait", "accepted", "waited"),
    [
        (-0.8, 0.0, True, True),
        (-0.8, -0.1, False, True),
        (-0.8, 31.0, False, True),
        (-2.1, 0.0, False, False),
        (30.0, 30.0, True, False),
        (30.01, 30.01, False, False),
    ],
)
async def test_wait_for_local_candle_boundary(offset, after_wait, accepted, waited):
    """Só espera perto da virada e revalida a abertura e o prazo após esperar."""
    open_epoch = 1795981800
    seconds = [open_epoch + offset]

    async def advance_clock(_delay):
        """Simula o instante do relógio local depois da suspensão."""
        seconds[0] = open_epoch + after_wait

    with (
        patch("src.infrastructure.handlers.trade_handler_requests.time.time", side_effect=lambda: seconds[0]),
        patch("src.infrastructure.handlers.trade_handler_requests.asyncio.sleep", side_effect=advance_clock) as sleep,
    ):
        params = {"_signal_candle_epoch": open_epoch - 300, "entry_window_seconds": 30}
        if accepted:
            await await_current_signal_candle(params)
        else:
            with pytest.raises(RuntimeError, match="Sinal expirou"):
                await await_current_signal_candle(params)
        assert sleep.await_count == int(waited)


@pytest.mark.asyncio
async def test_demo_live_aceita_anchor_configurado(monkeypatch):
    """Libera demo-live para o indice configurado em anchor/symbols."""
    from types import SimpleNamespace

    from src.application.services.orchestrator.laya_study_cycle import study_evidence
    from src.domain.models.laya_decision import LayaDecision
    from src.domain.models.laya_execution import LayaEntryWindow
    from src.infrastructure.handlers.laya_study_order import guard_laya_study_order

    monkeypatch.setattr("src.application.services.orchestrator.laya_study_cycle.time.time", lambda: 1025.0)
    monkeypatch.setattr("src.infrastructure.handlers.laya_study_order.time.time", lambda: 1025.0)
    cfg = {
        "anchor": "1HZ75V",
        "symbols": ["1HZ75V"],
        "laya": {"execution_mode": "demo_probe", "entry_window_seconds": 15},
        "data_handler": {"micro_granularity": 60},
        "risk_management": {"params": {"duration": 1, "duration_unit": "m"}},
    }
    window = LayaEntryWindow(candle_epoch=960, seconds=15.0, granularity=60)
    decision = LayaDecision("1HZ75V", TradeDirection.CALL, 0.55, 0.55, 0.45, 0.60, 10.0, {}, signal_signature="sig")
    orch = SimpleNamespace(config=cfg, trade_handler=SimpleNamespace(laya_demo_account_id="VRTC1"))
    ev = study_evidence(orch, decision, window)
    assert ev is not None and ev.study_id == "demo-live"

    handler = SimpleNamespace(
        config=cfg,
        laya_demo_account_id="VRTC1",
        deriv_account_id="VRTC1",
        trading_transport="ws",
        market_writer=SimpleNamespace(persist_contract_audit=lambda *_a, **_kw: None),
    )
    params = {
        "duration": 1,
        "duration_unit": "m",
        "stake_min": 1.0,
        "_laya_study": ev,
        "_laya_window": window,
        "_purchase_intent": object(),
    }
    assert guard_laya_study_order(handler, "1HZ75V", 5.0, params) is ev
