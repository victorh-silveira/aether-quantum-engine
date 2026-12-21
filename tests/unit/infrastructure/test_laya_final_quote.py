"""Nenhuma compra passa por cotacao invalida ou cap financeiro desatualizado."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.models.laya_execution import LayaEntryWindow
from src.domain.models.trade import TradeDirection
from src.infrastructure.handlers.laya_quote_sizing import resize_laya_proposal
from src.infrastructure.handlers.laya_study_order import resolve_fresh_laya_quote
from src.infrastructure.handlers.trade_handler_errors import (
    PayoutBreakevenVetoError,
    PurchaseOutcomeUnknownError,
    SignalExpiredError,
    SpotSlippageVetoError,
)
from src.infrastructure.handlers.trade_handler_proposal_quote import resolve_order_proposal
from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence
from tests.unit.infrastructure.test_trade_handler_laya import _handler


@pytest.mark.asyncio
@pytest.mark.parametrize("primeiro_spot", [659, 662])
async def test_recota_spot_fora_da_janela(monkeypatch, primeiro_spot):
    """Recota o tick da vela anterior ou ligeiramente à frente do relógio local."""
    monkeypatch.setattr("time.time", lambda: 661)
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    resolver = AsyncMock(
        side_effect=[("antiga", 1, 1.8, {"spot_time": primeiro_spot}), ("nova", 1, 1.8, {"spot_time": 660})]
    )
    params = {"_laya_window": LayaEntryWindow(600, 15, 60)}
    quote = await resolve_fresh_laya_quote(None, "R_10", TradeDirection.CALL, 1, params, {}, 5, resolver)
    assert quote[0] == "nova"
    assert resolver.await_count == 2


@pytest.mark.asyncio
async def test_timeout_da_cotacao_encerra_o_sinal(monkeypatch):
    """Converte o prazo vencido da proposta em veto antes da compra."""
    monkeypatch.setattr("time.time", lambda: 661)
    resolver = AsyncMock(side_effect=TimeoutError)
    params = {"_laya_window": LayaEntryWindow(600, 15, 60)}
    with pytest.raises(SignalExpiredError, match="sem spot Laya atualizado"):
        await resolve_fresh_laya_quote(None, "R_10", TradeDirection.CALL, 1, params, {}, 5, resolver)


@pytest.mark.asyncio
async def test_final_quote_recalculates_amount_and_emits_audit(caplog):
    handler = SimpleNamespace(ws=SimpleNamespace(send=AsyncMock(return_value={"balance": {"balance": 1000}})))
    resolver = AsyncMock(side_effect=[("p1", 20, 36, {}), ("p2", 10, 18, {})])
    synced_balances: list[float] = []
    params = {"_laya_sizing": {"probability": 0.57, "pending": 0, "config": {}, "on_balance": synced_balances.append}}
    with caplog.at_level("INFO", logger="AETH"):
        result = await resize_laya_proposal(
            handler, "R_10", TradeDirection.CALL, 20, params, {"amount": 20}, 10, resolver
        )
    assert result[0] == "p2"
    assert synced_balances == [1000.0, 1000.0]
    assert resolver.await_args.args[5]["amount"] == 10
    assert "source=FLOOR" in caplog.text and "RECOVERY | pending=$0.00" in caplog.text


@pytest.mark.asyncio
async def test_legacy_router_requires_exact_initial_stake_but_cannot_buy():
    """Reproduz a recotação histórica sem reabrir a rota operacional legada."""
    handler = _handler()
    handler.trading_transport = "rest"
    params = {
        "_laya_sizing": {
            "config": {
                "kelly": {"mode": "kelly_selective", "base_pct": 0.005, "floor_enabled": False},
                "recovery": {"enabled": False},
            },
            "probability": 0.65,
            "pending": 0,
            "initial": True,
        }
    }
    with pytest.raises(RuntimeError, match="fora do perfil"):
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, 4.99, params)
    handler.ws.send.assert_not_awaited()
    handler.ws.send.side_effect = [
        {"balance": {"balance": 1000}},
        {"proposal": {"id": "centavo-a-menos", "ask_price": 4.99, "payout": 8.88}},
        {"balance": {"balance": 1000}},
        {"proposal": {"id": "base-exata", "ask_price": 5, "payout": 8.9}},
    ]
    valid = await resolve_order_proposal(handler, "R_10", TradeDirection.PUT, 4.99, params, {"amount": 4.99}, 5)
    assert valid[:2] == ("base-exata", 5)
    assert [entry.args[0] for entry in handler.ws.send.await_args_list] == [
        {"balance": 1},
        {"amount": 4.99},
        {"balance": 1},
        {"amount": 5},
    ]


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
    params = {"_laya_sizing": {"probability": 0.57, "pending": 0, "config": {}}}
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


@pytest.fixture
def study_quote(monkeypatch):
    """Cria uma ordem de confirmação autorizada sem conexões externas."""
    clock = [905.0]
    monkeypatch.setattr("src.infrastructure.handlers.laya_study_order.time", SimpleNamespace(time=lambda: clock[0]))
    writer = SimpleNamespace(persist_contract_audit=AsyncMock())
    handler = _handler(market_writer=writer)
    handler.config["laya"] = {"execution_mode": "kelly"}
    handler.deriv_account_id = handler.laya_demo_account_id = "demo-1"
    evidence = LayaStudyEvidence("confirm-01", "demo-1", "model@test", "kelly", 0.7, 0.6, "cal-1")
    params = {
        "_laya_study": evidence,
        "_laya_window": LayaEntryWindow(600, 15.0),
        "_purchase_intent": SimpleNamespace(reserve=AsyncMock(), ensure_ready=MagicMock(), release=AsyncMock()),
        "_laya_spot_guard": {"candle_close": 100.0, "atr_14": 2.0, "max_slip_atr": 0.15, "signal_signature": "s1"},
        "laya_score_call": 0.35,
        "laya_score_put": 0.65,
        "duration": 5,
        "duration_unit": "m",
        "stake_min": 1.0,
    }
    proposal = {"id": "p", "ask_price": 1.0, "payout": 1.8, "spot": 100.0, "spot_time": 904}
    return handler, writer, params, proposal, clock


@pytest.mark.asyncio
@pytest.mark.parametrize("max_slip_atr", [0.0, 0.15])
async def test_buy_uses_final_proposal_and_records_model_version(study_quote, max_slip_atr):
    """Confere a proposta final, a intenção e a trilha dos dois escores."""
    handler, writer, params, proposal, _ = study_quote
    params["_laya_spot_guard"]["max_slip_atr"] = max_slip_atr
    handler.ws.send = AsyncMock(
        side_effect=[
            {"balance": {"balance": 1000}},
            {"proposal": proposal},
            {"buy": {"contract_id": 777, "buy_price": 1, "payout": 1.8, "date_expiry": 1205}},
        ]
    )
    result = await handler.buy_with_parameters("R_10", TradeDirection.PUT, 1, params)
    assert result.buy_price == 1 and result.expiry_time == 1205
    balance, quote, buy = [entry.args[0] for entry in handler.ws.send.await_args_list]
    assert balance == {"balance": 1} and buy == {"buy": "p", "price": 1}
    assert (quote["duration"], quote["duration_unit"], quote["amount"]) == (5, "m", 1)
    row = writer.persist_contract_audit.await_args.args[0]
    assert row["model_version"] == "model@test" and row["laya_study_id"] == "confirm-01"
    assert (row["laya_score_call"], row["laya_score_put"]) == (0.35, 0.65)
    assert row["laya_calibration_id"] == "cal-1" and row["quote_ev"] == pytest.approx(0.08)
    assert params["_purchase_intent"].reserve.await_args.kwargs["audit"]["laya_signal_signature"] == "s1"
    handler.trading_transport = "rest"
    with pytest.raises(RuntimeError, match="fora do perfil"):
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, 1, params)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"id": ""}, "preco invalido"),
        ({"ask_price": 1.01}, "stake calculada"),
        ({"ask_price": 0.999}, "stake calculada"),
        ({"payout": 1}, "stake calculada"),
        ({"payout": 1.5}, "dimensionamento ou pelo edge"),
        ({"spot_time": 999}, "compatível com a janela"),
        ({"spot_time": None}, "horário de spot"),
        ({"spot": None}, "spot ou fechamento"),
        ({"spot": 99.5}, "spot_slippage"),
    ],
)
async def test_study_quote_never_buys_with_invalid_final_proposal(study_quote, change, reason):
    """Cobre os vetos temporais, financeiros e de qualidade da proposta final."""
    handler, writer, params, proposal, _ = study_quote
    handler.ws.send.side_effect = [{"balance": {"balance": 1000}}, {"proposal": {**proposal, **change}}]
    with pytest.raises(RuntimeError, match=reason):
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, 1, params)
    assert handler.ws.send.await_count == 2
    params["_purchase_intent"].reserve.assert_not_awaited()
    writer.persist_contract_audit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guard", ["shadow", "account", "window", "stake", "legacy", "reconnect", "expired", "no_window"]
)
async def test_study_guard_when_preparing_dispatch(study_quote, guard):
    """Evita encaminhar compra se a autorização ou o prazo mudar."""
    handler, writer, params, proposal, clock = study_quote
    stake = 1
    if guard == "shadow":
        handler.config["laya"]["execution_mode"] = "shadow"
    elif guard == "account":
        handler.laya_demo_account_id = "outra-conta"
    elif guard == "window":
        params["_laya_window"] = LayaEntryWindow(600, 10)
    elif guard == "stake":
        stake = 0.5
    elif guard == "legacy":
        params = {"_laya_sizing": {}}
    elif guard == "no_window":
        del params["_laya_window"]

    async def reserve(*_args, **_kwargs):
        """Muda o relógio ou a geração enquanto a reserva está em andamento."""
        if guard == "reconnect":
            handler.ws.generation += 1
        else:
            clock[0] = 915

    expected_requests = 2 if guard in {"expired", "reconnect"} else 0
    if expected_requests:
        handler.ws.generation = 1
        handler.ws.send.side_effect = [{"balance": {"balance": 1000}}, {"proposal": proposal}]
        params["_purchase_intent"].reserve.side_effect = reserve
    with pytest.raises(RuntimeError):
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, stake, params)
    assert handler.ws.send.await_count == expected_requests
    if expected_requests:
        params["_purchase_intent"].release.assert_awaited_once()
    writer.persist_contract_audit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("reserve_age", [13, 15])
async def test_m1_dispatch_validates_window_at_send(study_quote, reserve_age):
    """Reserva uma vez, só despacha dentro da janela e audita duração e período M1."""
    handler, writer, params, proposal, clock = study_quote
    handler.config["data_handler"] = {"micro_granularity": 60}
    handler.config["risk_management"]["params"].update(duration=1, duration_unit="m")
    params["duration"] = 1
    params["_laya_window"] = LayaEntryWindow(840, 15.0, 60)
    handler.ws.send.side_effect = [
        {"balance": {"balance": 1000}},
        {"proposal": proposal},
        {"buy": {"contract_id": 777, "buy_price": 1, "payout": 1.8, "date_expiry": 973}},
    ]

    async def reserve(*_args, **_kwargs):
        """Simula latência no Redis antes do primeiro byte de compra."""
        clock[0] = 900 + reserve_age

    intent = params["_purchase_intent"]
    intent.reserve.side_effect = reserve
    if reserve_age == 15:
        with pytest.raises(SignalExpiredError):
            await handler.buy_with_parameters("R_10", TradeDirection.PUT, 1, params)
        intent.release.assert_awaited_once()
        writer.persist_contract_audit.assert_not_awaited()
        assert handler.ws.send.await_count == 2
    else:
        result = await handler.buy_with_parameters("R_10", TradeDirection.PUT, 1, params)
        assert result.expiry_time == 973
        assert handler.ws.send.await_args_list[-1].args[0] == {"buy": "p", "price": 1}
        assert handler.ws.send.await_args_list[1].args[0]["duration"] == 1
        intent.release.assert_not_awaited()
        writer.persist_contract_audit.assert_awaited_once()
    intent.reserve.assert_awaited_once()
    audit = intent.reserve.await_args.kwargs["audit"]
    assert (audit["laya_signal_period_seconds"], audit["laya_contract_duration_seconds"]) == (60, 60)


@pytest.mark.asyncio
async def test_demo_live_new_final_quote_can_lower_admissible_amount(study_quote):
    """Bloqueia cotação abaixo do teto bruto que supera o dimensionamento final."""
    handler, writer, params, proposal, _ = study_quote
    handler.config["laya"]["execution_mode"] = "demo_probe"
    handler.config["risk_management"]["kelly"] = {"floor_enabled": False, "base_pct": 0.005}
    params["_laya_study"] = LayaStudyEvidence("demo-live", "demo-1", "model@test", "demo_probe")
    params["_laya_initial"] = True
    handler.ws.send.side_effect = [
        {"balance": {"balance": 1000}},
        {"proposal": {**proposal, "ask_price": 6, "payout": 10.8}},
    ]
    with pytest.raises(RuntimeError, match="dimensionamento ou pelo edge"):
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, 6, params)
    params["_purchase_intent"].reserve.assert_not_awaited()
    writer.persist_contract_audit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [0.5368, 1 / 1.8])
async def test_demo_m1_veta_breakeven_antes_da_intencao(study_quote, score):
    """Veta escore abaixo ou igual ao equilíbrio com o payout final."""
    handler, writer, params, proposal, _ = study_quote
    handler.config["laya"]["execution_mode"] = "demo_probe"
    handler.config["data_handler"] = {"micro_granularity": 60}
    handler.config["risk_management"]["params"].update(duration=1, duration_unit="m")
    params.update(
        _laya_study=LayaStudyEvidence("demo-live", "demo-1", "model@test", "demo_probe"),
        _laya_window=LayaEntryWindow(840, 15, 60),
        laya_score_put=score,
        duration=1,
    )
    handler.ws.send.side_effect = [{"balance": {"balance": 1000}}, {"proposal": proposal}]
    with pytest.raises(PayoutBreakevenVetoError, match="score="):
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, 1, params)
    params["_purchase_intent"].reserve.assert_not_awaited()
    writer.persist_contract_audit.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("payout_final", [9.0, 8.0])
async def test_demo_m1_recota_stake_menor_sem_duplicar_compra(study_quote, payout_final):
    """Revalida o payout após reduzir a stake e só reserva a proposta elegível."""
    handler, _, params, proposal, _ = study_quote
    handler.config["laya"]["execution_mode"] = "demo_probe"
    handler.config["data_handler"] = {"micro_granularity": 60}
    handler.config["risk_management"]["params"].update(duration=1, duration_unit="m")
    handler.config["risk_management"]["kelly"] = {"floor_enabled": False, "base_pct": 0.005}
    params.update(
        _laya_study=LayaStudyEvidence("demo-live", "demo-1", "model@test", "demo_probe"),
        _laya_window=LayaEntryWindow(840, 15, 60),
        _laya_initial=True,
        duration=1,
    )
    handler.ws.send.side_effect = [
        {"balance": {"balance": 1000}},
        {"proposal": {**proposal, "ask_price": 6, "payout": 10.8}},
        {"balance": {"balance": 1000}},
        {"proposal": {**proposal, "id": "menor", "ask_price": 5, "payout": payout_final}},
        {"buy": {"contract_id": 777, "buy_price": 5, "payout": payout_final}},
    ]
    if payout_final == 8.0:
        params["laya_score_put"] = 0.60
        with pytest.raises(PayoutBreakevenVetoError):
            await handler.buy_with_parameters("R_10", TradeDirection.PUT, 6, params)
        params["_purchase_intent"].reserve.assert_not_awaited()
        assert handler.ws.send.await_count == 4
    else:
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, 6, params)
        assert params["_purchase_intent"].reserve.await_args.args == ("menor", 5.0)
        assert handler.ws.send.await_args.args[0] == {"buy": "menor", "price": 5.0}
    assert handler.ws.send.await_args_list[3].args[0]["amount"] == 5.0


@pytest.mark.asyncio
async def test_audit_write_failure_keeps_intent_for_reconciliation(study_quote):
    """Preserva a intenção quando o broker confirma e a gravação falha."""
    handler, writer, params, proposal, _ = study_quote
    handler.ws.send.side_effect = [
        {"balance": {"balance": 1000}},
        {"proposal": proposal},
        {"buy": {"contract_id": 777, "buy_price": 1, "payout": 1.8}},
    ]
    writer.persist_contract_audit.side_effect = RuntimeError("timescale indisponível")
    with pytest.raises(PurchaseOutcomeUnknownError, match="Auditoria"):
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, 1, params)
    params["_purchase_intent"].reserve.assert_awaited_once()
    params["_purchase_intent"].release.assert_not_awaited()
    assert handler.ws.send.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["shadow", "kelly"])
async def test_initial_laya_quote_without_evidence_does_not_use_broker(mode):
    """Impede cotação econômica quando faltam modo ativo ou probabilidade elegível."""
    from src.application.services.orchestrator.laya_sizing import quote_laya_sizing

    handler = SimpleNamespace(fetch_proposal_snapshot=AsyncMock())
    orch = SimpleNamespace(config={}, trade_handler=handler)
    with pytest.raises(RuntimeError, match="evidência de compra ausente"):
        await quote_laya_sizing(orch, SimpleNamespace(), mode=mode, probability=None)
    handler.fetch_proposal_snapshot.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_prequote_is_technical_error():
    from src.application.services.orchestrator.laya_sizing import quote_laya_sizing

    orch = SimpleNamespace(
        config={},
        state=SimpleNamespace(balance=1000),
        trade_handler=SimpleNamespace(fetch_proposal_snapshot=AsyncMock(return_value=None)),
    )
    with pytest.raises(RuntimeError, match="preliminar invalida"):
        await quote_laya_sizing(
            orch, SimpleNamespace(symbol="R_10", direction=TradeDirection.CALL), mode="kelly", probability=0.65
        )


@pytest.mark.asyncio
async def test_order_passes_financial_context_to_final_quote(monkeypatch):
    """Transmite escores originais e evidência congelada ao adaptador."""
    from src.application.services.orchestrator.execution_orders import place_order

    handler = SimpleNamespace(
        buy_with_parameters=AsyncMock(return_value=SimpleNamespace(contract_id=1, buy_price=1, payout=1.8))
    )
    orch = SimpleNamespace(
        config={"laya": {"execution_mode": "kelly"}},
        deriv_account_id="demo-1",
        trade_handler=handler,
        ws=SimpleNamespace(),
        state=SimpleNamespace(balance=0.0),
        logger=MagicMock(),
        risk_manager=SimpleNamespace(contract_to_symbol={}),
    )
    executor = SimpleNamespace(orch=orch)
    monkeypatch.setattr(
        "src.application.services.orchestrator.execution_orders._subscribe_open_contract_background", AsyncMock()
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.execution_orders.time", SimpleNamespace(time=lambda: 905)
    )
    evidence = LayaStudyEvidence("confirm-01", "demo-1", "model@test", "kelly", 0.7, 0.6, "cal-1")
    await place_order(
        executor,
        "R_10",
        TradeDirection.CALL,
        1,
        metrics={
            "laya_probability": 0.65,
            "study_evidence": evidence,
            "_order_candle_epoch": 600,
            "laya_prob_call": 0.65,
            "laya_prob_put": 0.35,
            "laya_signal_signature": "s1",
        },
    )
    params = handler.buy_with_parameters.await_args.kwargs["params"]
    assert params["_laya_study"] is evidence and params["_laya_window"] == LayaEntryWindow(600, 15)
    assert params["_laya_spot_guard"]["signal_signature"] == "s1"
    assert (params["laya_score_call"], params["laya_score_put"]) == (0.65, 0.35)


def test_validate_adverse_spot_slippage_guards():
    from src.infrastructure.handlers.trade_handler_proposal_quote import validate_adverse_spot_slippage

    validate_adverse_spot_slippage(TradeDirection.CALL, {"spot": 100.0}, {})
    guard = {"candle_close": 100.0, "atr_14": 2.0, "max_slip_atr": 0.1}
    with pytest.raises(SpotSlippageVetoError, match="spot"):
        validate_adverse_spot_slippage(TradeDirection.CALL, {}, {"_laya_spot_guard": guard})
    with pytest.raises(SpotSlippageVetoError, match="ATR válidos"):
        validate_adverse_spot_slippage(TradeDirection.CALL, {"spot": float("nan")}, {"_laya_spot_guard": guard})
    validate_adverse_spot_slippage(TradeDirection.CALL, {"spot": 100.15}, {"_laya_spot_guard": guard})
    validate_adverse_spot_slippage(TradeDirection.PUT, {"spot": 99.85}, {"_laya_spot_guard": guard})
    with pytest.raises(SpotSlippageVetoError, match="spot_slippage"):
        validate_adverse_spot_slippage(TradeDirection.CALL, {"spot": 100.30}, {"_laya_spot_guard": guard})
    with pytest.raises(SpotSlippageVetoError, match="spot_slippage"):
        validate_adverse_spot_slippage(TradeDirection.PUT, {"spot": 99.70}, {"_laya_spot_guard": guard})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,probability,expected", [("demo_probe", None, 50.0), ("kelly", 0.65, 50.0), ("kelly", 0.55, 0)]
)
async def test_initial_laya_quote_uses_unit_stake_and_economic_evidence(mode, probability, expected):
    """A pré-cotação usa stake normal (Base/Kelly) e Kelly respeita o limite inferior recebido."""
    from src.application.services.orchestrator.laya_sizing import quote_laya_sizing
    from src.domain.risk.laya_stake import demo_stake_sizing

    handler = SimpleNamespace(
        fetch_proposal_snapshot=AsyncMock(return_value={"rate": 0.78}),
    )
    orch = SimpleNamespace(config={}, state=SimpleNamespace(balance=1000), trade_handler=handler)
    decision = SimpleNamespace(symbol="R_10", direction=TradeDirection.CALL, probability=0.9)
    quote = await quote_laya_sizing(orch, decision, mode=mode, probability=probability)
    assert quote.stake == expected
    handler.fetch_proposal_snapshot.assert_awaited_once_with(
        "R_10", TradeDirection.CALL, 1, {"duration": 5, "duration_unit": "m"}
    )
    assert (
        demo_stake_sizing(
            1000, 0.78, {"kelly": {"base_pct": 0.005, "floor_enabled": False}}, "demo_probe", 0.5, 1.0
        ).stake
        == 5.0
    )
    rec = demo_stake_sizing(
        8703.05,
        0.78,
        {
            "params": {"stake_min": 1.0, "max_stake_pct": 0.05},
            "kelly": {"base_pct": 0.005, "max_base_pct": 0.0125, "floor_enabled": False, "fraction": 0.05},
            "recovery": {"enabled": True, "method": "loss_plus_win"},
        },
        "demo_probe",
        0.54,
        1.0,
        pending_loss=43.74,
    )
    assert rec.source == "RECOVERY" and rec.stake == 99.60


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["ok", "igual", "atraso", "payout", "limite", "persistente", "desligado", "sem_tempo"])
async def test_recotacao_demo_no_tick_seguinte(study_quote, monkeypatch, case):
    """Revalida o tick sem reservar intenção nem reenviar uma compra."""
    from src.infrastructure.handlers.laya_study_order import resolve_laya_study_quote

    h, _, params, _, clock = study_quote
    h.config["laya"]["execution_mode"] = "demo_probe"
    h.config["data_handler"] = {"micro_granularity": 60}
    h.config["risk_management"]["params"].update(duration=1, duration_unit="m")
    h.config["risk_management"]["kelly"] = {"floor_enabled": False, "base_pct": 0.005}
    h.config["orchestrator"]["execution"]["retry_slippage_once"] = case != "desligado"
    params.update(
        _laya_study=LayaStudyEvidence("demo-live", "demo-1", "model@test", "demo_probe"),
        _laya_window=LayaEntryWindow(840, 15, 60),
        duration=1,
        _laya_initial=True,
    )
    if case == "sem_tempo":
        clock[0] = 914.8

    async def wait(delay):
        clock[0] = 915 if case == "atraso" else 907

    monkeypatch.setattr("asyncio.sleep", wait)
    h.ws.send.side_effect = [{"balance": {"balance": 1000}}, {"balance": {"balance": 19 if case == "limite" else 1000}}]
    resolver = AsyncMock(
        side_effect=[
            ("a", 1, 1.8, {"spot": 99.5, "spot_time": 914 if case == "sem_tempo" else 904}),
            (
                "b",
                1,
                1.4 if case == "payout" else 1.8,
                {"spot": 99.5 if case == "persistente" else 100, "spot_time": 904 if case == "igual" else 906},
            ),
        ]
    )

    async def call():
        return await resolve_laya_study_quote(h, "R_10", TradeDirection.PUT, params, {"amount": 1}, 5, resolver)

    if case == "ok":
        assert (await call())[0] == "b"
    else:
        with pytest.raises((SignalExpiredError, SpotSlippageVetoError)):
            await call()
    assert resolver.await_count == (1 if case in ("atraso", "desligado", "sem_tempo") else 2)
    params["_purchase_intent"].reserve.assert_not_awaited()


@pytest.mark.asyncio
async def test_expira_durante_espera_spot(study_quote, monkeypatch):
    """Impede recotar após o relógio UTC alcançar a fronteira mais 15 s."""
    handler, _, params, _, clock = study_quote

    async def esperar(_delay):
        clock[0] = 915

    monkeypatch.setattr("asyncio.sleep", esperar)
    resolver = AsyncMock(side_effect=[("a", 1, 1.8, {"spot_time": 899})])
    with pytest.raises(SignalExpiredError, match="expirado"):
        await resolve_fresh_laya_quote(handler, "R_10", TradeDirection.PUT, 1, params, {}, 5, resolver)
    assert resolver.await_count == 1


@pytest.mark.parametrize("count", [0, 1])
def test_contador_persistido_define_primeira_ordem(count):
    """O reinício da aplicação preserva o contador de negócios da sessão."""
    from src.application.services.orchestrator.laya_sizing import is_initial_laya_order

    orch = SimpleNamespace(risk_manager=SimpleNamespace(session_trade_count=count))
    assert is_initial_laya_order(orch) == (count == 0)


@pytest.mark.asyncio
async def test_timeout_saldo_final_antes_da_intencao(study_quote):
    """Distingue a indisponibilidade de saldo da espera por spot."""
    handler, _, params, _, _ = study_quote
    handler.ws.send.side_effect = TimeoutError
    with pytest.raises(SignalExpiredError, match="saldo"):
        await handler.buy_with_parameters("R_10", TradeDirection.PUT, 1, params)
    params["_purchase_intent"].reserve.assert_not_awaited()
