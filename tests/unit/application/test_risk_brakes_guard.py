"""Testes unitarios do guarda de freios de risco integrado ao orquestrador."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.application.services.orchestrator.risk_brakes_guard import (
    build_risk_brakes_config,
    build_risk_snapshot,
    close_kill_switch_store,
    evaluate_orchestrator_risk_brakes,
    refresh_kill_switch_state,
    risk_brakes_block_reason,
)
from src.application.services.orchestrator.trading_cycle_entry_guards import (
    laya_cycle_entry_ready,
    trading_cycle_block_reason,
)
from src.infrastructure.state.kill_switch_store import KillSwitchState


def _ok_candles(count: int = 250, *, end_epoch: int = 15900) -> list[SimpleNamespace]:
    return [SimpleNamespace(epoch=end_epoch - (count - 1 - i) * 60) for i in range(count)]


def _make_orch(
    *,
    brakes: dict | None = None,
    pnl: float = 0.0,
    peak: float = 0.0,
    trades: int = 0,
    losses: int = 0,
    last_loss_epoch: float = 0.0,
    reconciliation_pending: bool = False,
    data_gap_active: bool = False,
    stale_quote: bool = False,
):
    """Cria stub enxuto de orquestrador para validar os freios."""
    risk_cfg = {} if brakes is None else {"brakes": brakes}
    candles = _ok_candles()
    return SimpleNamespace(
        anchor="R_10",
        config={"risk_management": risk_cfg},
        state=SimpleNamespace(balance=1000.0, initial_balance=1000.0),
        risk_manager=SimpleNamespace(
            initial_bankroll=1000.0,
            total_session_profit=pnl,
            peak_session_profit=peak,
            session_trade_count=trades,
            consecutive_losses=losses,
            last_loss_epoch=last_loss_epoch,
            daily_initial_bankroll=1000.0,
            daily_realized_pnl=0.0,
            daily_opened_trade_count=0,
            state_corrupted=False,
        ),
        stream=SimpleNamespace(get_closed_candles=lambda _s, _g: candles),
        last_tick_time=15959.0,
        _last_quote_captured_at=15959.0,
        _reconciliation_pending=reconciliation_pending,
        _data_gap_active=data_gap_active,
        _stale_quote_active=stale_quote,
    )


def test_build_config_defaults_and_values():
    """Valida leitura padrao e preenchimento explicito de limites."""
    default = build_risk_brakes_config(None)
    assert default.stop_loss_pct == 0.0
    assert default.kill_switch_active is False

    custom = build_risk_brakes_config(
        {
            "risk_management": {
                "brakes": {
                    "stop_loss_pct": 0.02,
                    "max_drawdown_pct": 0.03,
                    "max_trades_per_session": 10,
                    "max_consecutive_losses": 2,
                    "cooldown_seconds": 120.0,
                    "kill_switch_active": True,
                }
            }
        }
    )
    assert custom.stop_loss_pct == 0.02
    assert custom.max_drawdown_pct == 0.03
    assert custom.max_trades_per_session == 10
    assert custom.max_consecutive_losses == 2
    assert custom.cooldown_seconds == 120.0
    assert custom.kill_switch_active is True


def test_disabled_or_missing_brakes_do_not_block():
    """Nao bloqueia quando o bloco brakes esta ausente ou desativado."""
    assert risk_brakes_block_reason(_make_orch(brakes=None)) is None
    assert risk_brakes_block_reason(_make_orch(brakes={"enabled": False, "kill_switch_active": True})) is None


def test_enabled_brakes_allow_and_block():
    """Permite entrada valida e bloqueia stop-loss, drawdown, trades, cooldown e kill-switch."""
    ok_orch = _make_orch(
        brakes={
            "enabled": True,
            "stop_loss_pct": 0.02,
            "max_drawdown_pct": 0.03,
            "max_trades_per_session": 5,
            "max_consecutive_losses": 3,
            "cooldown_seconds": 300.0,
        }
    )
    assert risk_brakes_block_reason(ok_orch, now_epoch=15960.0) is None
    assert evaluate_orchestrator_risk_brakes(ok_orch, now_epoch=15960.0).allowed is True

    stop_orch = _make_orch(brakes={"enabled": True, "stop_loss_pct": 0.02}, pnl=-20.0)
    assert risk_brakes_block_reason(stop_orch, now_epoch=15960.0) == "risk_stop_loss"

    dd_orch = _make_orch(brakes={"enabled": True, "max_drawdown_pct": 0.03}, pnl=-10.0, peak=25.0)
    assert risk_brakes_block_reason(dd_orch, now_epoch=15960.0) == "risk_max_drawdown"

    kill_orch = _make_orch(brakes={"enabled": True, "kill_switch_active": True})
    assert risk_brakes_block_reason(kill_orch, now_epoch=15960.0) == "kill_switch_manual"

    gap_orch = _make_orch(brakes={"enabled": True}, data_gap_active=True)
    assert risk_brakes_block_reason(gap_orch, now_epoch=15960.0) == "data_gap"

    snap = build_risk_snapshot(ok_orch, now_epoch=15960.0)
    assert snap.now_epoch == 15960.0
    assert build_risk_snapshot(ok_orch).now_epoch > 0.0

    assert trading_cycle_block_reason(kill_orch) == "kill_switch_manual"


def test_real_data_gap_and_stale_quote_detection():
    """Detecta data_gap e stale_quote de forma fail-closed e nos limites exatos de 2s/3s."""
    now = 15960.0

    missing_tick_orch = _make_orch(brakes={"enabled": True})
    missing_tick_orch.last_tick_time = None
    assert risk_brakes_block_reason(missing_tick_orch, now_epoch=now) == "data_gap"

    tick_orch = _make_orch(brakes={"enabled": True})
    tick_orch.last_tick_time = now - 1.9
    assert risk_brakes_block_reason(tick_orch, now_epoch=now) is None
    tick_orch.last_tick_time = now - 2.1
    assert risk_brakes_block_reason(tick_orch, now_epoch=now) == "data_gap"
    tick_orch.last_tick_time = now + 2.0
    assert risk_brakes_block_reason(tick_orch, now_epoch=now) == "data_gap"

    no_stream_orch = _make_orch(brakes={"enabled": True})
    no_stream_orch.stream = None
    assert risk_brakes_block_reason(no_stream_orch, now_epoch=now) == "data_gap"

    few_candles_orch = _make_orch(brakes={"enabled": True})
    few_candles_orch.stream = SimpleNamespace(get_closed_candles=lambda _s, _g: _ok_candles(249))
    assert risk_brakes_block_reason(few_candles_orch, now_epoch=now) == "data_gap"

    dup_candles = _ok_candles(250)
    dup_candles[-1] = SimpleNamespace(epoch=dup_candles[-2].epoch)
    dup_orch = _make_orch(brakes={"enabled": True})
    dup_orch.stream = SimpleNamespace(get_closed_candles=lambda _s, _g: dup_candles)
    assert risk_brakes_block_reason(dup_orch, now_epoch=now) == "data_gap"

    gap_candles = _ok_candles(250)
    gap_candles[0] = SimpleNamespace(epoch=gap_candles[0].epoch - 60)
    hole_orch = _make_orch(brakes={"enabled": True})
    hole_orch.stream = SimpleNamespace(get_closed_candles=lambda _s, _g: gap_candles)
    assert risk_brakes_block_reason(hole_orch, now_epoch=now) == "data_gap"

    delayed_orch = _make_orch(brakes={"enabled": True})
    delayed_orch.stream = SimpleNamespace(get_closed_candles=lambda _s, _g: _ok_candles(250, end_epoch=15840))
    assert risk_brakes_block_reason(delayed_orch, now_epoch=now) == "data_gap"

    missing_quote_orch = _make_orch(brakes={"enabled": True})
    missing_quote_orch._last_quote_captured_at = None
    assert risk_brakes_block_reason(missing_quote_orch, now_epoch=now, quote_phase="pre_quote") is None
    assert risk_brakes_block_reason(missing_quote_orch, now_epoch=now, quote_phase="decision") == "stale_quote"

    quote_orch = _make_orch(brakes={"enabled": True})
    for age, phase, expected in (
        (1.9, "decision", None),
        (2.0, "decision", None),
        (2.1, "decision", "stale_quote"),
        (2.9, "send", None),
        (3.0, "send", None),
        (3.1, "send", "stale_quote"),
        (-1.5, "decision", "stale_quote"),
    ):
        quote_orch._last_quote_captured_at = now - age
        assert risk_brakes_block_reason(quote_orch, now_epoch=now, quote_phase=phase) == expected

    quote_orch._stale_quote_active = True
    assert risk_brakes_block_reason(quote_orch, now_epoch=now) == "stale_quote"

    no_rm_orch = _make_orch(brakes={"enabled": True})
    no_rm_orch.risk_manager = None
    assert risk_brakes_block_reason(no_rm_orch, now_epoch=now) == "risk_state_corrupted"

    ensure_calls: list[float] = []
    no_rm_orch.risk_manager = SimpleNamespace(
        initial_bankroll=1000.0,
        total_session_profit=0.0,
        peak_session_profit=0.0,
        session_trade_count=0,
        consecutive_losses=0,
        last_loss_epoch=0.0,
        daily_initial_bankroll=1000.0,
        daily_realized_pnl=0.0,
        daily_opened_trade_count=0,
        state_corrupted=False,
        ensure_daily_window=ensure_calls.append,
    )
    assert risk_brakes_block_reason(no_rm_orch, now_epoch=now) is None
    assert ensure_calls == [now]


@pytest.mark.asyncio
async def test_refresh_kill_switch_state_and_entry_ready():
    """Reutiliza cliente Redis, falha fechado em indisponibilidade e recupera quando saudavel."""
    disabled_orch = _make_orch(brakes={"enabled": False})
    await refresh_kill_switch_state(disabled_orch)
    assert disabled_orch._kill_switch_active is False
    assert disabled_orch._kill_switch_unavailable is False

    no_url_orch = _make_orch(brakes={"enabled": True})
    await refresh_kill_switch_state(no_url_orch)
    assert no_url_orch._kill_switch_unavailable is True
    no_url_orch.logger = MagicMock()
    await refresh_kill_switch_state(no_url_orch)
    assert no_url_orch._kill_switch_unavailable is True
    assert no_url_orch._kill_switch_error == "redis_url_ausente"
    no_url_orch.logger.warning.assert_called_once_with("KILL_SWITCH_UNAVAILABLE | causa=redis_url_ausente")
    assert risk_brakes_block_reason(no_url_orch, now_epoch=15960.0) == "kill_switch_unavailable"

    reused_store = SimpleNamespace(
        endpoint="redis://127.0.0.1:6380/0",
        read_state=AsyncMock(
            side_effect=[
                KillSwitchState(active=False, unavailable=False),
                KillSwitchState(active=False, unavailable=True, account_mode="real", error="TimeoutError: timeout"),
                KillSwitchState(active=False, unavailable=False),
            ]
        ),
        close=AsyncMock(),
    )
    url_orch = _make_orch(brakes={"enabled": True})
    url_orch.logger = MagicMock()
    url_orch._confirmed_account_mode = "real"
    url_orch.config["infra"] = {"redis": {"url": "redis://127.0.0.1:6379/0"}}
    with patch(
        "src.application.services.orchestrator.risk_brakes_guard.kill_switch_store_from_config",
        return_value=reused_store,
    ) as factory_mock:
        await refresh_kill_switch_state(url_orch)
        assert url_orch._kill_switch_unavailable is False
        await refresh_kill_switch_state(url_orch)
        url_orch.logger.warning.assert_called_once_with(
            "KILL_SWITCH_UNAVAILABLE | redis=%s | modo=%s | causa=%s",
            "redis://127.0.0.1:6380/0",
            "real",
            "TimeoutError: timeout",
        )
        assert url_orch._kill_switch_unavailable is True
        await refresh_kill_switch_state(url_orch)
        assert url_orch._kill_switch_unavailable is False
    factory_mock.assert_called_once_with(url_orch.config, account_mode="real")
    await close_kill_switch_store(url_orch)
    reused_store.close.assert_awaited_once()
    assert url_orch._kill_switch_store is None

    import time

    store_active = SimpleNamespace(read_state=AsyncMock(return_value=KillSwitchState(active=True, reason="manut")))
    orch = _make_orch(brakes={"enabled": True})
    orch._kill_switch_store = store_active
    orch.anchor = "R_10"
    orch.get_data_state_signature = lambda: "sig"
    orch.last_data_signature = ""
    orch.state.active_contracts = {}
    orch.state.pending_purchase = None
    orch.logger = SimpleNamespace(info=lambda *a, **k: None)
    with patch(
        "src.application.services.orchestrator.trading_cycle_entry_guards.m5_boundary_epoch",
        return_value=int(time.time()),
    ):
        assert await laya_cycle_entry_ready(orch) is False
        assert orch._cycle_block_reason == "kill_switch_manual"

        store_down = SimpleNamespace(read_state=AsyncMock(return_value=KillSwitchState(active=False, unavailable=True)))
        orch._kill_switch_store = store_down
        assert await laya_cycle_entry_ready(orch) is False
        assert orch._cycle_block_reason == "kill_switch_unavailable"


@pytest.mark.asyncio
async def test_trading_cycle_entry_without_runtime_instrumentor(monkeypatch):
    """Cobre ramo de telemetria quando business_instrumentor nao possui runtime."""
    from unittest.mock import MagicMock

    from src.application.services.orchestrator import trading_cycle_entry as cycle
    from src.domain.features.schema import LEGACY_TO_SEMANTIC
    from src.domain.models.laya_decision import LayaDecision
    from src.domain.models.trade import TradeDirection
    from src.infrastructure.handlers.trade_handler_errors import SignalExpiredError
    from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence

    boundary = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: boundary + 1)
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.65, 0.65, 0.35, 0.65, 1, {})
    snapshot = SimpleNamespace(to_dict=lambda: dict.fromkeys(LEGACY_TO_SEMANTIC, 1.0), atr_14=1)
    monkeypatch.setattr(cycle, "compute_indicators", lambda *_: snapshot)
    monkeypatch.setattr(cycle.laya_cycle_audit, "apply_demo_decision_policy", lambda *a: (decision, None))
    monkeypatch.setattr(cycle, "log_laya_cycle_decision", MagicMock())
    monkeypatch.setattr(cycle, "log_laya_cycle_sizing", MagicMock())
    monkeypatch.setattr(cycle, "evaluate_laya_skip", lambda *a, **k: SimpleNamespace(should_skip=False, reason="ok"))
    monkeypatch.setattr(cycle, "study_evidence", lambda *_: LayaStudyEvidence("estudo", "demo", "modelo", "demo_probe"))
    monkeypatch.setattr(
        cycle, "quote_laya_sizing", AsyncMock(return_value=SimpleNamespace(stake=1.0, edge=0.0, payout_rate=0.78))
    )
    orch = SimpleNamespace(
        config={"laya": {"execution_mode": "demo_probe"}, "risk_management": {"params": {"min_payout_rate": 0.0}}},
        anchor="R_10",
        logger=MagicMock(),
        laya=SimpleNamespace(decide=AsyncMock(return_value=decision)),
        state=SimpleNamespace(balance=100.0),
        executor=SimpleNamespace(execute_laya_order=AsyncMock(side_effect=SignalExpiredError())),
        business_instrumentor=SimpleNamespace(record_inference_radar=MagicMock(), record_cycle=MagicMock()),
    )
    candles = [SimpleNamespace(epoch=boundary - 300, close=100)]
    assert not await cycle._execute_laya_cycle(orch, candles)
    assert orch.business_instrumentor.record_inference_radar.call_count == 2


@pytest.mark.asyncio
async def test_trading_cycle_entry_and_execution_orders_veto_stale_quote(monkeypatch):
    """Veta entrada na fase decision (2s) e no envio na fase send (3s)."""
    from unittest.mock import MagicMock

    from src.application.services.orchestrator import (
        execution_orders,
        trading_cycle_entry as cycle,
    )
    from src.domain.features.schema import LEGACY_TO_SEMANTIC
    from src.domain.models.laya_decision import LayaDecision
    from src.domain.models.trade import TradeDirection
    from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence

    boundary = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: boundary + 1)
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.65, 0.65, 0.35, 0.65, 1, {})
    snapshot = SimpleNamespace(to_dict=lambda: dict.fromkeys(LEGACY_TO_SEMANTIC, 1.0), atr_14=1)
    monkeypatch.setattr(cycle, "compute_indicators", lambda *_: snapshot)
    monkeypatch.setattr(cycle.laya_cycle_audit, "apply_demo_decision_policy", lambda *a: (decision, None))
    monkeypatch.setattr(cycle, "log_laya_cycle_decision", MagicMock())
    monkeypatch.setattr(cycle, "evaluate_laya_skip", lambda *a, **k: SimpleNamespace(should_skip=False, reason="ok"))
    monkeypatch.setattr(cycle, "study_evidence", lambda *_: LayaStudyEvidence("estudo", "demo", "modelo", "demo_probe"))
    monkeypatch.setattr(
        cycle, "quote_laya_sizing", AsyncMock(return_value=SimpleNamespace(stake=1.0, edge=0.0, payout_rate=0.78))
    )
    orch = _make_orch(brakes={"enabled": True})
    orch.stream = SimpleNamespace(get_closed_candles=lambda _s, _g: _ok_candles(250, end_epoch=boundary - 60))
    orch.config["laya"] = {"execution_mode": "demo_probe"}
    orch.config["risk_management"]["params"] = {"min_payout_rate": 0.0}
    orch.last_tick_time = boundary
    orch._last_quote_captured_at = boundary - 10.0
    orch.logger = MagicMock()
    orch.laya = SimpleNamespace(decide=AsyncMock(return_value=decision))
    orch.executor = SimpleNamespace(execute_laya_order=AsyncMock())
    candles = [SimpleNamespace(epoch=boundary - 300, close=100)]
    assert not await cycle._execute_laya_cycle(orch, candles)
    assert orch._laya_veto_reason == "stale_quote"
    orch.executor.execute_laya_order.assert_not_awaited()

    orch.config["risk_management"]["sizing"] = {"mode": "fixed_min"}
    orch.trade_handler = SimpleNamespace(buy_with_parameters=AsyncMock())
    executor = SimpleNamespace(orch=orch)
    assert await execution_orders.place_order(executor, "R_10", TradeDirection.CALL, 1.0, None) is None
    orch.trade_handler.buy_with_parameters.assert_not_awaited()


@pytest.mark.asyncio
async def test_risk_state_missing_corrupted_and_kill_switch_before_send():
    """Bloqueia quando risk_manager falta/corrompe e rele kill-switch antes do envio."""
    from unittest.mock import MagicMock

    from src.application.services.orchestrator import execution_orders
    from src.domain.models.trade import TradeDirection

    orch_none = _make_orch(brakes={"enabled": True})
    orch_none.risk_manager = None
    assert risk_brakes_block_reason(orch_none, now_epoch=15959.0) == "risk_state_corrupted"

    orch_nan = _make_orch(brakes={"enabled": True})
    orch_nan.risk_manager.consecutive_losses = float("nan")
    assert risk_brakes_block_reason(orch_nan, now_epoch=15959.0) == "risk_state_corrupted"

    orch_bool = _make_orch(brakes={"enabled": True})
    orch_bool.risk_manager.session_trade_count = True
    assert risk_brakes_block_reason(orch_bool, now_epoch=15959.0) == "risk_state_corrupted"

    # Kill-switch ativado entre decisao e envio bloqueia buy_with_parameters
    orch_send = _make_orch(brakes={"enabled": True})
    orch_send.logger = MagicMock()
    orch_send.config["risk_management"]["sizing"] = {"mode": "fixed_min"}
    orch_send.config["infra"] = {"redis": {"url": "redis://127.0.0.1:6379/0"}}
    orch_send.last_tick_time = 15959.0
    orch_send._last_quote_captured_at = 15959.0
    orch_send.trade_handler = SimpleNamespace(buy_with_parameters=AsyncMock())
    executor = SimpleNamespace(orch=orch_send)

    orch_send._kill_switch_store = SimpleNamespace(
        read_state=AsyncMock(return_value=KillSwitchState(active=True, reason="emergencia"))
    )
    with patch("time.time", return_value=15959.5):
        assert await execution_orders.place_order(executor, "R_10", TradeDirection.CALL, 1.0, 1) is None
    orch_send.trade_handler.buy_with_parameters.assert_not_awaited()

    # Redis caindo entre decisao e envio tambem bloqueia buy_with_parameters
    orch_send._kill_switch_store = SimpleNamespace(
        read_state=AsyncMock(return_value=KillSwitchState(active=False, unavailable=True, error="down"))
    )
    with patch("time.time", return_value=15959.5):
        assert await execution_orders.place_order(executor, "R_10", TradeDirection.CALL, 1.0, 1) is None
    orch_send.trade_handler.buy_with_parameters.assert_not_awaited()


def test_real_risk_manager_none_last_loss_and_tick_buffer_fallback():
    """RiskManager real com last_loss_epoch=None e fallback para tick_buffer nao bloqueiam."""
    from src.domain.risk.risk_manager import RiskManager

    now = 15960.0
    orch = _make_orch(brakes={"enabled": True})
    rm = RiskManager(orch.config["risk_management"])
    rm.set_initial_bankroll(1000.0)
    orch.risk_manager = rm
    orch.last_tick_time = None
    orch.stream = SimpleNamespace(
        get_closed_candles=lambda _s, _g: _ok_candles(250),
        tick_buffer=SimpleNamespace(latest_tick_epoch=lambda _s: 15958.5),
    )
    assert risk_brakes_block_reason(orch, now_epoch=now) is None

    rm.consecutive_losses = 1
    assert risk_brakes_block_reason(orch, now_epoch=now) == "risk_state_corrupted"

    rm.consecutive_losses = 0
    for bad_loss in (-1.0, True, float("nan")):
        rm.last_loss_epoch = bad_loss  # type: ignore[assignment]
        assert risk_brakes_block_reason(orch, now_epoch=now) == "risk_state_corrupted"

    rm.last_loss_epoch = None
    orch.stream.tick_buffer = SimpleNamespace(latest_tick_epoch=lambda _s: None)
    assert risk_brakes_block_reason(orch, now_epoch=now) == "data_gap"
    orch.stream.tick_buffer = SimpleNamespace(latest_tick_epoch=lambda _s: 15950.0)
    assert risk_brakes_block_reason(orch, now_epoch=now) == "data_gap"
