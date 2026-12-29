"""Testes unitarios da porta linear, runner de aplicacao e adaptadores Paper/MT5."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.application.ports.linear_broker import LayaLinearDecisionPort, LinearBrokerPort
from src.application.services.linear_runner import LinearExecutionService
from src.domain.decision.linear_gates import LinearGateConfig
from src.domain.decision.linear_logl2_policy import LinearLogL2Model
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.linear_order import LinearOrderRequest, LinearSide
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.brokers import MT5LinearBrokerAdapter, PaperLinearBrokerAdapter


def _candles(count: int = 55) -> list[Candle]:
    return [
        Candle(
            "frxUSDJPY",
            150.0 + i * 0.01,
            150.05 + i * 0.01,
            149.98 + i * 0.01,
            150.02 + i * 0.01,
            datetime.fromtimestamp(1798400000 + i * 900, tz=UTC),
            1798400000 + i * 900,
        )
        for i in range(count)
    ]


class _FakeLayaDecider:
    def __init__(self, direction: TradeDirection = TradeDirection.CALL, prob: float = 0.60) -> None:
        self.direction = direction
        self.prob = prob

    async def decide(self, symbol: str, candles: list[Candle], indicators: dict[str, float], settings_context: dict):
        _ = (candles, settings_context)
        p_call = self.prob if self.direction is TradeDirection.CALL else 1.0 - self.prob
        p_put = 1.0 - p_call
        return LayaDecision(
            symbol=symbol,
            direction=self.direction,
            probability=self.prob,
            prob_call=p_call,
            prob_put=p_put,
            confidence=self.prob,
            latency_ms=12.0,
            indicators=indicators,
            model_version="convaiinnovations/laya",
        )


@pytest.mark.asyncio
async def test_paper_linear_broker_e_execution_service():
    """Executa abertura, TP e liquidacao via Laya + indicadores respeitando teto de 5%."""
    broker = PaperLinearBrokerAdapter(initial_balance=10000.0, default_price=150.0, spread_bps=0.5)
    assert isinstance(broker, LinearBrokerPort)
    broker.set_mid_price("frxUSDJPY", 150.0)
    decider = _FakeLayaDecider()
    assert isinstance(decider, LayaLinearDecisionPort)

    with pytest.raises(ValueError, match="5%"):
        LinearExecutionService(broker, decider, symbol="frxUSDJPY", risk_pct=0.06)
    with pytest.raises(ValueError, match="invalidos"):
        LinearExecutionService(broker, decider, symbol="frxUSDJPY", take_profit_bps=0.0)
    with pytest.raises(ValueError, match="invalidos"):
        LinearExecutionService(broker, decider, symbol="frxUSDJPY", stop_loss_bps=-1.0)
    with pytest.raises(ValueError, match="invalidos"):
        LinearExecutionService(broker, decider, symbol="frxUSDJPY", daily_target_pct=0.02, base_profit_pct=0.03)
    with pytest.raises(ValueError, match="recovery invalido"):
        LinearExecutionService(broker, decider, symbol="frxUSDJPY", recovery_mode="desconhecido")

    svc_long = LinearExecutionService(
        broker,
        decider,
        symbol="frxUSDJPY",
        risk_pct=0.05,
        daily_target_pct=0.02,
        gate_config=LinearGateConfig(enabled=False),
    )
    assert (
        await LinearExecutionService(
            broker, decider, symbol="frxUSDJPY", gate_config=LinearGateConfig(enabled=True, max_spread_bps=0.1)
        ).evaluate_and_execute(_candles())
        is None
    )
    pos_long = await svc_long.evaluate_and_execute(_candles())
    assert pos_long is not None and pos_long.side is LinearSide.LONG
    assert pos_long.stop_loss_price is None
    svc_epoch = LinearExecutionService(
        broker,
        decider,
        symbol="frxUSDJPY",
        gate_config=LinearGateConfig(
            enabled=True,
            max_spread_bps=999.0,
            max_entry_drift_atr=0.0,
            require_consensus=False,
            min_ensemble_margin=0.0,
            min_adx=0.0,
            max_atr_ratio=999.0,
            min_hurst=0.0,
            exhaustion_adx=0.0,
        ),
    )
    assert await svc_epoch.evaluate_and_execute(_candles()) is not None
    assert await svc_epoch.evaluate_and_execute(_candles()) is None
    assert await broker.has_open_position(pos_long.position_id) is True
    assert pos_long.take_profit_price > pos_long.entry_price
    broker.set_mid_price("frxUSDJPY", 150.15)
    out_long = await svc_long.settle_position(pos_long)
    assert await broker.has_open_position(pos_long.position_id) is False
    assert out_long.net_bps > 0.0 and broker.balance > 10000.0

    broker.balance = 10250.0
    assert await svc_long.evaluate_and_execute(_candles()) is None
    assert svc_long.daily_target_reached is True

    broker.balance = 10000.0
    svc_short = LinearExecutionService(
        broker,
        _FakeLayaDecider(TradeDirection.PUT, 0.60),
        symbol="frxUSDJPY",
        risk_pct=0.05,
        stop_loss_bps=20.0,
        recovery_mode="recovery_capped",
        gate_config=LinearGateConfig(enabled=False),
    )
    pos_short = await svc_short.evaluate_and_execute(_candles())
    assert pos_short is not None and pos_short.side is LinearSide.SHORT
    assert pos_short.take_profit_price < pos_short.entry_price
    assert pos_short.stop_loss_price is not None and pos_short.stop_loss_price > pos_short.entry_price
    broker.set_mid_price("frxUSDJPY", 150.50)
    out_loss = await svc_short.settle_position(pos_short)
    assert out_loss.pnl_usd < 0.0
    next_candles = _candles()
    next_candles[-1] = replace(next_candles[-1], epoch=next_candles[-1].epoch + 1800)
    pos_rec = await svc_short.evaluate_and_execute(next_candles)
    assert pos_rec is not None
    broker.set_mid_price("frxUSDJPY", 149.80)
    out_win = await svc_short.settle_position(pos_rec)
    assert out_win.pnl_usd > 0.0
    assert await broker.get_order_sizing_specs("frxUSDJPY", LinearSide.LONG, 0.0, 0.0) == (
        0.0,
        100.0,
        0.01,
        0.01,
        100.0,
    )

    class _ZeroCapBroker(PaperLinearBrokerAdapter):
        async def get_order_sizing_specs(self, symbol, side, entry_price, take_profit_price):
            _ = (symbol, side, entry_price, take_profit_price)
            return 2500.0, 1000000.0, 0.01, 0.01, 100.0

    svc_zero = LinearExecutionService(
        _ZeroCapBroker(), decider, symbol="frxUSDJPY", risk_pct=0.05, gate_config=LinearGateConfig(enabled=False)
    )
    assert await svc_zero.evaluate_and_execute(_candles()) is None

    cons_long = LinearLogL2Model("frxUSDJPY", 900, (0.0,) * 18, (1.0,) * 18, (0.0,) * 18, 1.0, 0.03, "c-v1")
    cons_short = LinearLogL2Model("frxUSDJPY", 900, (0.0,) * 18, (1.0,) * 18, (0.0,) * 18, -2.0, 0.03, "c-v1")
    pos_c1 = await LinearExecutionService(
        broker,
        decider,
        symbol="frxUSDJPY",
        granularity_seconds=3600,
        consensus_model=cons_long,
        gate_config=LinearGateConfig(enabled=False),
    ).evaluate_and_execute(_candles())
    assert pos_c1 is not None and pos_c1.side is LinearSide.LONG
    pos_c2 = await LinearExecutionService(
        broker,
        decider,
        symbol="frxUSDJPY",
        granularity_seconds=900,
        consensus_model=cons_short,
        gate_config=LinearGateConfig(enabled=False),
    ).evaluate_and_execute(_candles())
    assert pos_c2 is not None and pos_c2.side is LinearSide.SHORT


def _fake_mt5(
    *,
    init_ok: bool = True,
    retcode: int = 10009,
    has_account: bool = True,
    has_tick: bool = True,
    filling_mode: int | None = 1,
    digits: int | None = 3,
    trade_allowed: bool = True,
    volume_min: float = 0.01,
    volume_step: float = 0.01,
    volume_max: float = 50.0,
    contract_size: float = 100000.0,
):
    mt5 = MagicMock()
    mt5.TRADE_ACTION_DEAL = 1
    mt5.ORDER_TYPE_BUY = 0
    mt5.ORDER_TYPE_SELL = 1
    mt5.ORDER_TIME_GTC = 0
    mt5.ORDER_FILLING_FOK = 0
    mt5.ORDER_FILLING_IOC = 1
    mt5.ORDER_FILLING_RETURN = 2
    mt5.TRADE_RETCODE_DONE = 10009
    mt5.initialize.return_value = init_ok
    mt5.terminal_info.return_value = SimpleNamespace(trade_allowed=trade_allowed)
    mt5.account_info.return_value = SimpleNamespace(balance=5000.0) if has_account else None
    mt5.symbol_info.return_value = (
        SimpleNamespace(
            filling_mode=filling_mode,
            digits=digits,
            volume_min=volume_min,
            volume_step=volume_step,
            volume_max=volume_max,
            trade_contract_size=contract_size,
        )
        if filling_mode is not None
        else None
    )
    mt5.symbol_info_tick.return_value = SimpleNamespace(bid=150.00, ask=150.015) if has_tick else None
    mt5.positions_get.return_value = (SimpleNamespace(ticket=777),)
    mt5.order_calc_profit.return_value = 250.0
    mt5.order_calc_margin.return_value = 100.0
    mt5.order_send.return_value = SimpleNamespace(retcode=retcode, order=777, price=150.015, comment="Done")
    return mt5


@pytest.mark.asyncio
async def test_mt5_linear_broker_adapter_e_erros(monkeypatch):
    """Testa MT5LinearBrokerAdapter com modulo injetado, import tardio e erros."""
    fake = _fake_mt5(filling_mode=1, digits=3)
    adapter = MT5LinearBrokerAdapter(mt5_module=fake)
    assert isinstance(adapter, LinearBrokerPort)
    assert await adapter.get_balance() == 5000.0
    bid, ask, spread = await adapter.get_tick_quote("frxUSDJPY")
    assert bid == 150.0 and ask == 150.015 and spread > 0.0

    req_long = LinearOrderRequest("frxUSDJPY", LinearSide.LONG, 0.10, 150.015, 150.2014, spread, 0.60, "v1")
    assert await adapter.get_order_sizing_specs("frxUSDJPY", LinearSide.LONG, 150.015, 150.2014) == (
        250.0,
        100.0,
        0.01,
        0.01,
        50.0,
    )
    pos = await adapter.open_position(req_long)
    assert await adapter.has_open_position(pos.position_id) is True
    sent_open = fake.order_send.call_args_list[-1].args[0]
    assert "sl" not in sent_open and sent_open["tp"] == 150.201 and sent_open["type_filling"] == 0
    out = await adapter.close_position(pos.position_id, 150.10, "horizon_m15")
    assert out.position_id == "777"

    req_sl = LinearOrderRequest("frxUSDJPY", LinearSide.LONG, 0.10, 150.015, 150.2014, spread, 0.60, "v1", 149.8016)
    pos_sl = await adapter.open_position(req_sl)
    sent_sl = fake.order_send.call_args_list[-1].args[0]
    assert sent_sl["sl"] == 149.802 and pos_sl.stop_loss_price == 149.802

    fake_ioc = _fake_mt5(filling_mode=2, digits=3)
    adapter_ioc = MT5LinearBrokerAdapter(mt5_module=fake_ioc)
    req_short = LinearOrderRequest("frxUSDJPY", LinearSide.SHORT, 0.10, 150.00, 149.80, spread, 0.60, "v1")
    pos_s = await adapter_ioc.open_position(req_short)
    assert fake_ioc.order_send.call_args_list[-1].args[0]["type_filling"] == 1
    await adapter_ioc.close_position(pos_s.position_id, 149.90, "horizon_m15")

    fake_ret = _fake_mt5(filling_mode=None, digits=None)
    del fake_ret.symbol_select
    fake_ret.order_send.return_value = SimpleNamespace(retcode=10009, order="non_digit", price=150.015, comment="Done")
    adapter_ret = MT5LinearBrokerAdapter(mt5_module=fake_ret)
    await adapter_ret.get_tick_quote("frxUSDJPY")
    pos_ret = await adapter_ret.open_position(req_long)
    assert await adapter_ret.has_open_position(pos_ret.position_id) is True
    sent_ret = fake_ret.order_send.call_args_list[-1].args[0]
    assert sent_ret["type_filling"] == 2 and sent_ret["tp"] == 150.2014
    await adapter_ret.close_position(pos_ret.position_id, 150.10, "horizon_m15")

    fake_tp = _fake_mt5(filling_mode=1, digits=3, volume_min=0.5, volume_step=0.01, volume_max=50.0, contract_size=1.0)
    fake_tp.positions_get.return_value = ()
    fake_tp.history_deals_get.return_value = (SimpleNamespace(price=2997.5, profit=37.5),)
    adapter_tp = MT5LinearBrokerAdapter(mt5_module=fake_tp)
    req_idx = LinearOrderRequest("1HZ25V", LinearSide.LONG, 0.01, 2990.0, 2997.5, 0.70, 0.60, "v1")
    pos_tp = await adapter_tp.open_position(req_idx)
    assert pos_tp.volume_lots == 0.5
    out_tp = await adapter_tp.close_position(pos_tp.position_id, 2995.0, "horizon_3600s")
    assert out_tp.exit_reason == "tp_or_external_close" and out_tp.pnl_usd == 37.5

    fake_tp_fb = _fake_mt5(filling_mode=1, digits=3)
    fake_tp_fb.positions_get.return_value = ()
    del fake_tp_fb.history_deals_get
    adapter_tp_fb = MT5LinearBrokerAdapter(mt5_module=fake_tp_fb)
    pos_tp_fb = await adapter_tp_fb.open_position(req_long)
    out_tp_fb = await adapter_tp_fb.close_position(pos_tp_fb.position_id, 150.10, "horizon_3600s")
    assert out_tp_fb.exit_reason == "tp_or_external_close"

    fake_tp_empty_deals = _fake_mt5(filling_mode=1, digits=3)
    fake_tp_empty_deals.positions_get.return_value = ()
    fake_tp_empty_deals.history_deals_get.return_value = ()
    adapter_tp_ed = MT5LinearBrokerAdapter(mt5_module=fake_tp_empty_deals)
    pos_tp_ed = await adapter_tp_ed.open_position(req_long)
    await adapter_tp_ed.close_position(pos_tp_ed.position_id, 150.10, "horizon_3600s")

    fake_tp_no_profit = _fake_mt5(filling_mode=1, digits=3)
    fake_tp_no_profit.positions_get.return_value = ()
    fake_tp_no_profit.history_deals_get.return_value = (SimpleNamespace(price=150.20, profit=None),)
    adapter_tp_np = MT5LinearBrokerAdapter(mt5_module=fake_tp_no_profit)
    pos_tp_np = await adapter_tp_np.open_position(req_long)
    await adapter_tp_np.close_position(pos_tp_np.position_id, 150.10, "horizon_3600s")

    fake_nolim = _fake_mt5(filling_mode=1, digits=3, volume_min=0.01, volume_step=0.0, volume_max=0.0)
    fake_nolim.order_calc_profit.return_value = None
    fake_nolim.order_calc_margin.return_value = None
    adapter_nolim = MT5LinearBrokerAdapter(mt5_module=fake_nolim)
    specs_fb = await adapter_nolim.get_order_sizing_specs("frxUSDJPY", LinearSide.SHORT, 150.0, 149.75)
    assert specs_fb[0] > 0.0 and specs_fb[1] == 0.0
    pos_nl = await adapter_nolim.open_position(req_long)
    assert pos_nl.volume_lots == 0.10

    monkeypatch.setattr(
        "src.infrastructure.brokers.mt5_linear_broker.importlib.import_module", lambda _name: _fake_mt5()
    )
    lazy_adapter = MT5LinearBrokerAdapter()
    assert await lazy_adapter.get_balance() == 5000.0

    with pytest.raises(RuntimeError, match="Algo Trading"):
        await MT5LinearBrokerAdapter(mt5_module=_fake_mt5(trade_allowed=False)).open_position(req_long)
    with pytest.raises(RuntimeError, match="inicializar"):
        await MT5LinearBrokerAdapter(mt5_module=_fake_mt5(init_ok=False)).get_balance()
    with pytest.raises(RuntimeError, match="indisponivel"):
        await MT5LinearBrokerAdapter(mt5_module=_fake_mt5(has_account=False)).get_balance()
    with pytest.raises(RuntimeError, match="Cotacao MT5"):
        await MT5LinearBrokerAdapter(mt5_module=_fake_mt5(has_tick=False)).get_tick_quote("frxUSDJPY")

    bad_send = MT5LinearBrokerAdapter(mt5_module=_fake_mt5(retcode=10004))
    with pytest.raises(RuntimeError, match="enviar ordem MT5"):
        await bad_send.open_position(req_long)

    ok_then_fail = _fake_mt5(retcode=10009)
    ok_then_fail.order_send.side_effect = [
        SimpleNamespace(retcode=10009, order=888, price=150.015, comment="Done"),
        SimpleNamespace(retcode=10004, comment="Rejected"),
    ]
    bad_close = MT5LinearBrokerAdapter(mt5_module=ok_then_fail)
    pos_fail = await bad_close.open_position(req_long)
    with pytest.raises(RuntimeError, match="encerrar posicao MT5"):
        await bad_close.close_position(pos_fail.position_id, 150.10, "horizon_m15")


@pytest.mark.asyncio
async def test_linear_runner_zscore_atr_e_paroli():
    """Valida gate Z-Score 20, TP/SL por ATR e ciclo WIN/LOSS do modo anti_martingale."""
    from datetime import UTC, datetime, timedelta

    from src.domain.decision.linear_gates import LinearGateConfig

    broker = PaperLinearBrokerAdapter(initial_balance=1000.0, default_price=1.10, spread_bps=0.5)
    decider = _FakeLayaDecider(TradeDirection.CALL, 0.55)
    with pytest.raises(ValueError, match="Parametros lineares"):
        LinearExecutionService(broker, decider, tp_atr_mult=-1.0)

    svc = LinearExecutionService(
        broker,
        decider,
        symbol="EURUSD",
        granularity_seconds=86400,
        risk_pct=0.05,
        daily_target_pct=0.10,
        base_profit_pct=0.02,
        recovery_mode="anti_martingale",
        gate_config=LinearGateConfig(min_zscore=2.0),
        tp_atr_mult=2.0,
        sl_atr_mult=1.0,
    )
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    flat = [
        Candle("EURUSD", 1.10, 1.102, 1.098, 1.10, t0 + timedelta(days=i), 1700000000 + i * 86400) for i in range(60)
    ]
    assert await svc.evaluate_and_execute(flat) is None

    extreme = list(flat)
    for k in range(20):
        c = 1.10 + (0.001 if k % 2 == 0 else -0.001)
        extreme[39 + k] = Candle(
            "EURUSD", c, c + 0.002, c - 0.002, c, t0 + timedelta(days=39 + k), 1700000000 + (39 + k) * 86400
        )
    extreme[-1] = Candle("EURUSD", 1.10, 1.10, 1.05, 1.05, t0 + timedelta(days=59), 1700000000 + 59 * 86400)
    broker.set_mid_price("EURUSD", 1.05)
    pos = await svc.evaluate_and_execute(extreme)
    assert pos is not None and pos.side is LinearSide.LONG
    assert pos.stop_loss_price is not None

    broker.set_mid_price("EURUSD", 1.08)
    await svc.settle_position(pos, reason="tp_win")
    assert svc._win_streak == 1

    extreme2 = list(extreme)
    extreme2[-1] = Candle("EURUSD", 1.05, 1.15, 1.05, 1.15, t0 + timedelta(days=60), 1700000000 + 60 * 86400)
    broker.set_mid_price("EURUSD", 1.15)
    pos2 = await svc.evaluate_and_execute(extreme2)
    assert pos2 is not None and pos2.side is LinearSide.SHORT
    broker.set_mid_price("EURUSD", 1.20)
    await svc.settle_position(pos2, reason="sl_loss")
    assert svc._win_streak == 0
