from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator.execution_orders import place_order
from src.domain.models.trade import Contract, TradeDirection, TradeStatus
from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence


_EPOCH_VELA = 1_764_000_000


@pytest.mark.asyncio
async def test_sombra_bloqueia_ordem_mesmo_com_metricas_de_compra():
    """A fronteira de execução recusa um sinal sem modo de compra."""
    orch = SimpleNamespace(config={}, trade_handler=SimpleNamespace(buy_with_parameters=AsyncMock()))
    result = await place_order(SimpleNamespace(orch=orch), "R_10", TradeDirection.CALL, 1, metrics=_metricas_probe())
    assert result is None
    orch.trade_handler.buy_with_parameters.assert_not_awaited()


def _metricas_probe(**extra):
    """Fornece a identidade e os escores de um sinal de pesquisa."""
    return {
        "laya_probability": 0.65,
        "laya_prob_call": 0.65,
        "laya_prob_put": 0.35,
        "laya_signal_signature": "sinal",
        "_order_candle_epoch": _EPOCH_VELA,
        "study_evidence": LayaStudyEvidence("estudo", "demo", "revisão", "demo_probe"),
        **extra,
    }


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


@pytest.mark.asyncio
@pytest.mark.parametrize("idade", [0.0, 13.0, 14.99, 15.0])
async def test_ordem_laya_mantem_cinco_minutos_ate_expirar_janela(monkeypatch, idade):
    """Garante o prazo estrito de entrada e a duração contratual integral."""
    monkeypatch.setattr("time.time", lambda: _EPOCH_VELA + 300 + idade)
    monkeypatch.setattr(
        "src.application.services.orchestrator.execution_orders._subscribe_open_contract_background", AsyncMock()
    )
    contrato = Contract(31, "p31", TradeStatus.OPEN, 1.0, 1.8, "R_10", TradeDirection.CALL, 1.0, _EPOCH_VELA + 613)
    comprar = AsyncMock(return_value=contrato)
    orch = SimpleNamespace(
        config={"laya": {"execution_mode": "demo_probe", "entry_window_seconds": 15}},
        deriv_account_id="demo",
        ws=SimpleNamespace(),
        trade_handler=SimpleNamespace(buy_with_parameters=comprar),
        risk_manager=SimpleNamespace(contract_to_symbol={}),
        trading_transport="ws",
        logger=MagicMock(),
    )
    resultado = await place_order(
        SimpleNamespace(orch=orch), "R_10", TradeDirection.CALL, 1.0, duration=7, metrics=_metricas_probe()
    )
    if idade >= 15:
        assert resultado is None
        comprar.assert_not_awaited()
        return
    assert resultado is contrato
    parametros = comprar.await_args.kwargs["params"]
    assert (parametros["duration"], parametros["duration_unit"]) == (5, "m")
    assert parametros["_laya_window"].remaining(_EPOCH_VELA + 300 + idade) == pytest.approx(15 - idade)
    assert resultado.expiry_time == _EPOCH_VELA + 613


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
        "EXEC_SPOT | %s %s | close_t=%.4f | prop_spot=%s | entry_spot=%.4f | diff=%+.4f",
        "R_10",
        "CALL",
        4900.0,
        "n/a",
        4900.25,
        0.25,
    )

    from src.application.services.orchestrator.orchestrator_settlement_queue import enqueue_contract_settlement

    orch._pending_exec_spot[88] = ("R_10", "PUT", 4910.0)
    await enqueue_contract_settlement(orch, {})
    await enqueue_contract_settlement(orch, {"proposal_open_contract": {"contract_id": 88, "entry_spot": 4909.5}})
    assert 88 not in orch._pending_exec_spot


@pytest.mark.asyncio
async def test_place_order_returns_none_on_spot_slippage_veto(monkeypatch):
    from src.domain.risk.risk_manager import RiskManager
    from src.infrastructure.handlers.trade_handler_errors import SpotSlippageVetoError

    orch = MagicMock()
    monkeypatch.setattr("time.time", lambda: _EPOCH_VELA + 313)
    orch.config = {
        "laya": {"execution_mode": "demo_probe"},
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
        metrics=_metricas_probe(laya_probability=0.57, candle_close=4976.6, atr_14=2.5),
    )
    assert res is None
    guard = orch.trade_handler.buy_with_parameters.await_args.kwargs["params"]["_laya_spot_guard"]
    assert guard == {"candle_close": 4976.6, "atr_14": 2.5, "max_slip_atr": 0.1, "signal_signature": "sinal"}


@pytest.mark.asyncio
async def test_place_order_logs_exec_spot_with_candle_close(caplog, monkeypatch):
    from src.domain.risk.risk_manager import RiskManager

    contract = Contract(
        contract_id=999,
        proposal_id="p1",
        status=TradeStatus.OPEN,
        symbol="R_10",
        direction=TradeDirection.CALL,
        buy_price=10.0,
        payout=19.53,
        stake=10.0,
        expiry_time=1794000300,
        entry_spot=100.25,
    )
    inst = MagicMock()
    monkeypatch.setattr("time.time", lambda: _EPOCH_VELA + 313)
    orch = SimpleNamespace(
        _active_cycle_id=1,
        _last_atr_14=2.5,
        config={
            "laya": {"execution_mode": "demo_probe"},
            "orchestrator": {"execution": {}},
            "risk_management": {"params": {"stake_min": 1.0}},
        },
        deriv_account_id="demo",
        logger=MagicMock(),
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
            "R_10",
            TradeDirection.CALL,
            10.0,
            metrics=_metricas_probe(candle_close=100.20),
        )
    assert placed is contract
    inst.track_contract_probability.assert_called_once_with(999, 0.65)
    inst.runtime.record_spot_slippage.assert_called_once()
    assert (
        "EXEC_SPOT | R_10 CALL | close_t=100.2000 | prop_spot=n/a | entry_spot=100.2500 | diff=+0.0500" in caplog.text
    )
