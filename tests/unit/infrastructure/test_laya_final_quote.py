"""Nenhuma compra passa por cotacao invalida ou cap financeiro desatualizado."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.domain.models.trade import TradeDirection
from src.infrastructure.handlers.laya_quote_sizing import resize_laya_proposal
from src.infrastructure.handlers.trade_handler_errors import SignalExpiredError
from src.infrastructure.handlers.trade_handler_proposal_quote import resolve_order_proposal
from tests.unit.infrastructure.test_trade_handler_laya import _handler


@pytest.mark.asyncio
async def test_final_quote_recalculates_amount_and_emits_audit(caplog):
    handler = SimpleNamespace(ws=SimpleNamespace(send=AsyncMock(return_value={"balance": {"balance": 1000}})))
    resolver = AsyncMock(side_effect=[("p1", 20, 36, {}), ("p2", 10, 18, {})])
    synced_balances: list[float] = []
    params = {"_laya_sizing": {"probability": 0.5, "pending": 0, "config": {}, "on_balance": synced_balances.append}}
    with caplog.at_level("INFO", logger="AETH"):
        result = await resize_laya_proposal(
            handler, "R_10", TradeDirection.CALL, 20, params, {"amount": 20}, 10, resolver
        )
    assert result[0] == "p2"
    assert synced_balances == [1000.0, 1000.0]
    assert resolver.await_args.args[5]["amount"] == 10
    assert "source=FLOOR" in caplog.text and "RECOVERY | pending=$0.00" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "balance,proposal,match",
    [
        (0, ("p", 10, 18, {}), "saldo atual"),
        ("NaN", ("p", 10, 18, {}), "saldo atual"),
        (1000, ("", 10, 18, {}), "payout ou ID"),
        (1000, ("p", 10, None, {}), "payout ou ID"),
        (1000, ("p", 20, 36, {}), "instavel"),
    ],
)
async def test_bad_final_quotes_never_buy(balance, proposal, match):
    handler = SimpleNamespace(ws=SimpleNamespace(send=AsyncMock(return_value={"balance": {"balance": balance}})))
    params = {"_laya_sizing": {"probability": 0.5, "pending": 0, "config": {}}}
    with pytest.raises(RuntimeError, match=match):
        await resize_laya_proposal(
            handler, "R_10", TradeDirection.CALL, 10, params, {}, 10, AsyncMock(return_value=proposal)
        )


@pytest.mark.asyncio
async def test_low_payout_never_buys():
    handler = SimpleNamespace(ws=SimpleNamespace(send=AsyncMock(return_value={"balance": {"balance": 1000}})))
    params = {"_laya_sizing": {"probability": 0.5, "pending": 0, "config": {"params": {"min_payout_rate": 0.75}}}}
    with pytest.raises(RuntimeError, match="payout abaixo do minimo"):
        await resize_laya_proposal(
            handler, "R_10", TradeDirection.CALL, 10, params, {}, 10, AsyncMock(return_value=("p", 10, 16.5, {}))
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("probability,reason", [(0.50, "sem edge positivo"), (0.56, "stake Kelly inviavel")])
async def test_kelly_selective_without_executable_stake_never_buys(probability, reason):
    handler = SimpleNamespace(ws=SimpleNamespace(send=AsyncMock(return_value={"balance": {"balance": 1000}})))
    params = {
        "_laya_sizing": {
            "probability": probability,
            "pending": 0,
            "config": {
                "params": {"min_stake_pct": 0.0, "max_stake_pct": 0.05},
                "kelly": {"mode": "kelly_selective", "floor_enabled": False, "fraction": 0.05},
                "recovery": {"enabled": False},
            },
        }
    }
    with pytest.raises(RuntimeError, match=reason):
        await resize_laya_proposal(
            handler, "R_10", TradeDirection.CALL, 10, params, {}, 10, AsyncMock(return_value=("p", 10, 18, {}))
        )


@pytest.mark.asyncio
async def test_kelly_selective_converges_despite_payout_cent_rounding():
    handler = SimpleNamespace(ws=SimpleNamespace(send=AsyncMock(return_value={"balance": {"balance": 9431.17}})))
    params = {
        "_laya_sizing": {
            "probability": 0.5988,
            "pending": 0,
            "config": {
                "params": {"min_stake_pct": 0.0, "max_stake_pct": 0.05},
                "kelly": {"mode": "kelly_selective", "floor_enabled": False, "fraction": 0.05, "max_base_pct": 0.0125},
                "recovery": {"enabled": False},
            },
        }
    }
    # Payout liquido de 31,05 para 39,81 deixa a stake calculada a um centavo da cotacao.
    resolver = AsyncMock(return_value=("p_ok", 39.81, 70.86, {}))
    result = await resize_laya_proposal(
        handler, "R_10", TradeDirection.CALL, 39.81, params, {"amount": 39.81}, 10, resolver
    )
    assert result[0] == "p_ok"
    assert resolver.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["viavel", "acima_alvo", "expirado", "expirado_na_resposta"])
async def test_conservative_quote_after_observed_cent_rounding(result, monkeypatch, caplog):
    """Reproduz os tres valores observados e testa a ultima proposta sem enviar compra."""
    clock = SimpleNamespace(time=lambda: now[0])
    now = [905.0]
    monkeypatch.setattr("src.infrastructure.handlers.trade_handler_requests.time", clock)
    handler = SimpleNamespace(ws=SimpleNamespace(send=AsyncMock(return_value={"balance": {"balance": 9881.41}})))
    amounts = [(5.07, 9.04), (6.14, 10.95), (6.26, 11.16), (6.04, 10.77 if result == "viavel" else 10.76)]
    requested = []

    async def resolve(_handler, _symbol, _direction, stake, _params, request, _timeout):
        """Confere a stake pedida contra o roteiro de respostas da Deriv."""
        index = len(requested)
        ask, gross = amounts[index]
        assert stake == request["amount"] == ask
        requested.append(stake)
        if (result == "expirado" and index == 2) or (result == "expirado_na_resposta" and index == 3):
            now[0] = 916.0
        return str(index), ask, gross, {}

    params = {
        "_signal_candle_epoch": 600,
        "entry_window_seconds": 15,
        "_laya_sizing": {
            "probability": 0.5663,
            "pending": 0,
            "config": {
                "params": {"min_payout_rate": 0.75},
                "kelly": {"mode": "kelly_selective", "floor_enabled": False, "fraction": 0.05},
                "recovery": {"enabled": False},
            },
        },
    }
    with caplog.at_level("INFO", logger="AETH"):
        if result == "viavel":
            proposal = await resize_laya_proposal(
                handler, "R_10", TradeDirection.CALL, 5.07, params, {"amount": 5.07}, 10, resolve
            )
            assert proposal[:3] == ("3", 6.04, 10.77)
            assert "KELLY_RECOTACAO | tentativa=4 | stake=$6.04 | alvo=$6.16" in caplog.text
        else:
            error = SignalExpiredError if result.startswith("expirado") else RuntimeError
            match = "expirou" if result.startswith("expirado") else "instavel"
            with pytest.raises(error, match=match):
                await resize_laya_proposal(
                    handler, "R_10", TradeDirection.CALL, 5.07, params, {"amount": 5.07}, 10, resolve
                )
    assert requested == ([5.07, 6.14, 6.26] if result == "expirado" else [5.07, 6.14, 6.26, 6.04])
    assert all(call.args[0] == {"balance": 1} for call in handler.ws.send.await_args_list)


@pytest.mark.asyncio
async def test_real_proposal_router_reads_balance_then_validates_quote():
    handler = SimpleNamespace(
        ws=SimpleNamespace(
            send=AsyncMock(
                side_effect=[{"balance": {"balance": 1000}}, {"proposal": {"id": "p", "ask_price": 10, "payout": 18}}]
            )
        )
    )
    params = {"_laya_sizing": {"probability": 0.5, "pending": 0, "config": {}}}
    assert (await resolve_order_proposal(handler, "R_10", TradeDirection.PUT, 10, params, {}, 10))[0] == "p"


@pytest.mark.asyncio
async def test_buy_uses_final_proposal_and_records_model_version():
    writer = SimpleNamespace(enqueue_contract_audit=AsyncMock())
    handler = _handler(market_writer=writer)
    handler.ws.send = AsyncMock(
        side_effect=[
            {"balance": {"balance": 1000}},
            {"proposal": {"id": "p", "ask_price": 10, "payout": 18}},
            {"buy": {"contract_id": 777, "buy_price": 10, "payout": 18}},
        ]
    )
    params = {
        "_laya_sizing": {"probability": 0.5, "pending": 0, "config": {}},
        "_indicator_model_version": "approved-test",
        "duration": 5,
    }
    result = await handler.buy_with_parameters("R_10", TradeDirection.PUT, 10, params)
    assert result.buy_price == 10
    assert handler.ws.send.call_args.args[0] == {"buy": "p", "price": 10}
    row = writer.enqueue_contract_audit.await_args.args[0]
    assert row["model_version"] == "approved-test" and row["signal_prob"] == 0.5
    handler.trading_transport = "rest"
    with pytest.raises(RuntimeError, match="WSS verificavel"):
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, 10, params)


@pytest.mark.asyncio
async def test_missing_prequote_is_technical_error():
    from src.application.services.orchestrator.laya_sizing import quote_laya_sizing

    orch = SimpleNamespace(
        config={}, trade_handler=SimpleNamespace(fetch_proposal_snapshot=AsyncMock(return_value=None))
    )
    with pytest.raises(RuntimeError, match="preliminar invalida"):
        await quote_laya_sizing(orch, SimpleNamespace(symbol="R_10", direction=TradeDirection.CALL))


@pytest.mark.asyncio
async def test_order_passes_financial_context_to_final_quote(monkeypatch):
    from src.application.services.orchestrator.execution_orders import place_order
    from src.domain.risk.risk_manager import RiskManager

    handler = SimpleNamespace(
        buy_with_parameters=AsyncMock(return_value=SimpleNamespace(contract_id=1, buy_price=10, payout=18))
    )
    orch = SimpleNamespace(
        config={},
        risk_manager=RiskManager(),
        trade_handler=handler,
        ws=SimpleNamespace(),
        state=SimpleNamespace(balance=0.0),
    )
    executor = SimpleNamespace(orch=orch)
    monkeypatch.setattr(
        "src.application.services.orchestrator.execution_orders._subscribe_open_contract_background", AsyncMock()
    )
    await place_order(
        executor, "R_10", TradeDirection.CALL, 10, metrics={"laya_probability": 0.5, "laya_model_version": "test-model"}
    )
    params = handler.buy_with_parameters.await_args.kwargs["params"]
    assert params["_laya_sizing"]["probability"] == 0.5
    assert params["_indicator_model_version"] == "test-model"
    params["_laya_sizing"]["on_balance"](1234.56)
    assert orch.state.balance == 1234.56


def test_validate_adverse_spot_slippage_guards():
    from src.infrastructure.handlers.trade_handler_errors import SpotSlippageVetoError
    from src.infrastructure.handlers.trade_handler_proposal_quote import validate_adverse_spot_slippage

    validate_adverse_spot_slippage(TradeDirection.CALL, {"spot": 100.0}, {})
    guard = {"candle_close": 100.0, "atr_14": 2.0, "max_slip_atr": 0.1}
    validate_adverse_spot_slippage(TradeDirection.CALL, {}, {"_laya_spot_guard": guard})
    validate_adverse_spot_slippage(TradeDirection.CALL, {"spot": float("nan")}, {"_laya_spot_guard": guard})
    validate_adverse_spot_slippage(TradeDirection.CALL, {"spot": 100.15}, {"_laya_spot_guard": guard})
    validate_adverse_spot_slippage(TradeDirection.PUT, {"spot": 99.85}, {"_laya_spot_guard": guard})
    with pytest.raises(SpotSlippageVetoError, match="spot_slippage"):
        validate_adverse_spot_slippage(TradeDirection.CALL, {"spot": 100.30}, {"_laya_spot_guard": guard})
    with pytest.raises(SpotSlippageVetoError, match="spot_slippage"):
        validate_adverse_spot_slippage(TradeDirection.PUT, {"spot": 99.70}, {"_laya_spot_guard": guard})


@pytest.mark.asyncio
async def test_initial_laya_quote_revalidates_exact_base_and_session_scales():
    """O primeiro preço usa a banca atual e a próxima liquidação libera o Kelly."""
    from src.application.services.orchestrator.laya_sizing import quote_laya_sizing

    config = {
        "kelly": {"mode": "kelly_selective", "base_pct": 0.005, "fraction": 0.05, "max_base_pct": 0.0125},
        "recovery": {"enabled": False},
    }
    handler = SimpleNamespace(
        fetch_proposal_snapshot=AsyncMock(return_value={"rate": 0.78}),
        ws=SimpleNamespace(send=AsyncMock(return_value={"balance": {"balance": 9877.28}})),
    )
    orch = SimpleNamespace(
        config={"risk_management": config},
        state=SimpleNamespace(balance=10000),
        trade_handler=handler,
        risk_manager=SimpleNamespace(pending_loss=0),
        _session_wins=0,
        _session_losses=0,
    )
    decision = SimpleNamespace(symbol="R_10", direction=TradeDirection.CALL, probability=0.65)
    first = await quote_laya_sizing(orch, decision)
    assert first.stake == handler.fetch_proposal_snapshot.await_args.args[2] == 50.0
    params = {"_laya_sizing": {"config": config, "probability": 0.65, "pending": 0, "initial": True}}
    resolver = AsyncMock(side_effect=[("old", 50, 89.00, {}), ("new", 49.39, 87.91, {})])
    proposal = await resize_laya_proposal(
        handler, "R_10", TradeDirection.CALL, 50.0, params, {"amount": 50.0}, 10, resolver
    )
    assert proposal[:2] == ("new", 49.39)
    orch._session_losses = 1
    assert (await quote_laya_sizing(orch, decision)).stake > first.stake
