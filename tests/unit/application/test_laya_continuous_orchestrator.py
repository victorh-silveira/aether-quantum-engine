"""Testes de integracao unitaria do ciclo continuo Laya no R_10 M5."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import laya_study_cycle
from src.application.services.orchestrator.cycle_indicators_logger import log_laya_cycle_decision
from src.application.services.orchestrator.engine_mode import ENGINE_MODE_EXECUTE, resolve_engine_mode
from src.application.services.orchestrator.trading_cycle_entry import (
    prepare_orchestrator_run_loop,
    run_trading_cycle_if_ready,
)
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.domain.services.virtual_loss_gate import VirtualLossState, VirtualPendingDecision
from src.infrastructure.handlers.trade_handler_errors import SignalExpiredError
from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence


_EVIDENCIA_PROBE = LayaStudyEvidence("estudo", "conta-demo", "revisão", "demo_probe")


def _m5_candles(count: int = 70, *, period: int = 300) -> list[Candle]:
    base = 1_764_000_000
    return [
        Candle(
            "R_10",
            6500.0 + i,
            6501.5 + i,
            6499.0 + i,
            6501.0 + i,
            datetime.fromtimestamp(base + i * period, tz=UTC),
            base + i * period,
        )
        for i in range(count)
    ]


@pytest.mark.asyncio
async def test_m1_virtual_loss_recovers_exact_close_and_retries_persistence(monkeypatch):
    """A perda virtual usa a vela-alvo após um salto e bloqueia até gravar o snapshot."""
    earlier = VirtualLossState(
        losses=1, pending=VirtualPendingDecision(600, TradeDirection.CALL, 100.0), period_seconds=60
    )
    target = SimpleNamespace(epoch=660, close=99.0)
    later = SimpleNamespace(epoch=720, close=101.0)
    stream = SimpleNamespace(get_closed_candles=MagicMock(return_value=[target, later]))
    orch = SimpleNamespace(
        _virtual_loss_state=earlier,
        anchor="R_10",
        config={"data_handler": {"micro_granularity": 60}, "laya": {"virtual_loss": {"enabled": True, "threshold": 2}}},
        stream=stream,
        state_store=object(),
        logger=MagicMock(),
    )
    save = AsyncMock(side_effect=[OSError("Redis indisponível"), True])
    monkeypatch.setattr(laya_study_cycle, "save_full_state", save)
    laya_study_cycle.settle_pending_virtual_loss(orch, later)
    stream.get_closed_candles.assert_called_once_with("R_10", 60)
    assert orch._virtual_loss_state == VirtualLossState(losses=2, period_seconds=60)
    assert not await laya_study_cycle.persist_virtual_loss_transition(orch, earlier, processed_epoch=660)
    assert orch._virtual_loss_persistence_pending and orch._virtual_loss_processed_epoch == 660
    assert await laya_study_cycle.retry_virtual_loss_persistence(orch)
    assert not orch._virtual_loss_persistence_pending and save.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "entry",
        "m1_demo_live",
        "m1_virtual",
        "m1_gap_redis",
        "m1_skip",
        "gap",
        "expired",
        "consensus",
        "consensus_skip",
        "recovered",
        "duplicate",
        "missing_quote",
        "quote_deadline",
    ],
)
async def test_continuous_laya_cycle_never_skips_and_logs(monkeypatch, scenario):
    period = 60 if scenario.startswith("m1_") else 300
    candles = _m5_candles(70, period=period)
    monkeypatch.setattr("time.time", lambda: candles[-1].epoch + period)
    logger = MagicMock()
    decision = LayaDecision(
        symbol="R_10",
        direction=TradeDirection.CALL,
        probability=0.75,
        prob_call=0.75,
        prob_put=0.25,
        confidence=0.75,
        latency_ms=33.2,
        indicators={"ema_20": 6560.0},
    )
    orch = SimpleNamespace(
        anchor="R_10",
        config={
            "anchor": "R_10",
            "laya": {"execution_mode": "demo_probe", "min_stake_pct": 0.01, "max_stake_pct": 0.05, "stake_min": 1.0},
            "data_handler": {"micro_granularity": period},
            "orchestrator": {"signature_boundary_seconds": period},
        },
        state=SimpleNamespace(balance=1000.0, active_contracts={}),
        ws=SimpleNamespace(is_running=True),
        stream=SimpleNamespace(is_synchronized=True, get_closed_candles=lambda sym, g: candles),
        laya=SimpleNamespace(decide=AsyncMock(return_value=decision)),
        trade_handler=SimpleNamespace(fetch_proposal_snapshot=AsyncMock(return_value={"rate": 0.8})),
        risk_manager=SimpleNamespace(pending_loss=0.0),
        executor=SimpleNamespace(execute_laya_order=AsyncMock(return_value=True)),
        logger=logger,
        running=True,
        is_trading=False,
        _reconciliation_pending=False,
        _cycle_seq=0,
        _active_cycle_id=0,
        _last_processed_epoch=0,
        _last_evaluated_boundary_epoch=0,
        last_data_signature="",
        _last_cluster_cycle_end=0.0,
        _last_cycle_cluster_executed=False,
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.process_redis_settlement_queue",
        AsyncMock(),
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.study_evidence",
        lambda *_: (
            LayaStudyEvidence("demo-live", "conta-demo", "revisão", "demo_probe")
            if scenario == "m1_demo_live"
            else _EVIDENCIA_PROBE
        ),
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry_guards.get_data_state_signature",
        lambda _o: "sig_1",
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.commit_trading_cycle_data_signature",
        lambda o: setattr(o, "last_data_signature", "sig_1"),
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.mark_bar_processed",
        AsyncMock(side_effect=lambda o, _sym, ep: setattr(o, "_last_processed_epoch", ep)),
    )

    if scenario in {"consensus", "consensus_skip"}:
        orch.config["trading"] = {"mode": "demo"}
        orch.config["laya"]["bollinger_consensus_demo_x"] = 0.49

    prepare_orchestrator_run_loop(orch)
    orch.market_ws = SimpleNamespace(is_running=True)
    if scenario in {"m1_virtual", "m1_gap_redis", "m1_skip"}:
        orch.config["laya"]["virtual_loss"] = {"enabled": True, "threshold": 2}
        if scenario == "m1_gap_redis":
            anterior = VirtualPendingDecision(candles[0].epoch - 180, TradeDirection.CALL, 100.0)
            orch._virtual_loss_state = VirtualLossState(1, anterior, period)
            orch.state_store = object()
            monkeypatch.setattr(laya_study_cycle, "save_full_state", AsyncMock(side_effect=OSError))
        if scenario == "m1_skip":
            monkeypatch.setattr(
                "src.application.services.orchestrator.trading_cycle_entry.evaluate_laya_skip",
                lambda *_args, **_kwargs: SimpleNamespace(should_skip=True, reason="filtro"),
            )
        assert not await run_trading_cycle_if_ready(orch)
        orch.executor.execute_laya_order.assert_not_awaited()
        if scenario == "m1_gap_redis":
            assert orch._virtual_loss_state == VirtualLossState(period_seconds=60)
            assert orch._virtual_loss_persistence_pending
            orch.laya.decide.assert_not_awaited()
        if scenario == "m1_virtual":
            assert orch._virtual_loss_processed_epoch == candles[-1].epoch
        return
    if scenario == "quote_deadline":
        orch.trade_handler.fetch_proposal_snapshot.side_effect = TimeoutError
        orch.business_instrumentor = MagicMock()
        assert not await run_trading_cycle_if_ready(orch)
        orch.trade_handler.fetch_proposal_snapshot.assert_awaited_once()
        orch.executor.execute_laya_order.assert_not_awaited()
        orch.business_instrumentor.record_cycle.assert_called_once_with(
            "R_10", is_execution=False, reason="prazo_cotacao"
        )
        return
    if scenario == "consensus_skip":
        from dataclasses import replace

        orch.business_instrumentor = MagicMock()
        orch.laya.decide.return_value = replace(decision, prob_call=0.5005, prob_put=0.4995)
        assert logger.info.call_args.args[-1] == 0.49
        assert not await run_trading_cycle_if_ready(orch)
        orch.trade_handler.fetch_proposal_snapshot.assert_not_awaited()
        orch.business_instrumentor.record_cycle.assert_called_once_with(
            "R_10", is_execution=False, reason="conflito_bollinger"
        )
        return
    if scenario == "missing_quote":
        orch.business_instrumentor = MagicMock()
        orch.trade_handler.fetch_proposal_snapshot.return_value = None
        assert not await run_trading_cycle_if_ready(orch)
        orch.executor.execute_laya_order.assert_not_awaited()
        orch.business_instrumentor.record_cycle.assert_called_once_with(
            "R_10", is_execution=False, reason="cotacao_indisponivel"
        )
        assert orch.running and orch._last_processed_epoch == candles[-1].epoch
        return
    if scenario == "recovered":
        orch._idle_block_reason = "reconciliation_pending"
        orch._reconciliation_pending = True
        assert not await run_trading_cycle_if_ready(orch)
        orch.laya.decide.assert_not_awaited()
        orch._reconciliation_pending = False
    if scenario == "duplicate":
        orch._last_processed_epoch = candles[-1].epoch
        assert not await run_trading_cycle_if_ready(orch)
        orch.laya.decide.assert_not_awaited()
        return
    if scenario == "gap":
        candles.pop(-2)
        assert await run_trading_cycle_if_ready(orch) is False
        orch.laya.decide.assert_not_awaited()
        return
    if scenario == "expired":
        orch.business_instrumentor = MagicMock()
        orch.executor.execute_laya_order.side_effect = SignalExpiredError("idade=30.06s")
        assert await run_trading_cycle_if_ready(orch) is False
        logger.error.assert_not_called()
        skips = [call for call in logger.info.call_args_list if call.args[3:4] == ("atraso_vela",)]
        assert len(skips) == 1
        return
    assert resolve_engine_mode(orch.config) == ENGINE_MODE_EXECUTE
    ok = await run_trading_cycle_if_ready(orch)
    assert ok is True
    if scenario == "consensus":
        assert orch.executor.execute_laya_order.await_args.args[0].direction is TradeDirection.PUT
        return
    orch.laya.decide.assert_awaited_once()
    orch.executor.execute_laya_order.assert_awaited_once()
    stake_arg = orch.executor.execute_laya_order.await_args.args[1]
    assert stake_arg == (50.0 if scenario == "m1_demo_live" else 1.0)
    assert orch.executor.execute_laya_order.await_args.args[2] == candles[-1].epoch
    assert orch.trade_handler.fetch_proposal_snapshot.await_args.args[3] == {
        "duration": period // 60,
        "duration_unit": "m",
    }
    logged = [
        call.args[0] % call.args[1:] if len(call.args) > 1 else call.args[0]
        for call in (*logger.info.call_args_list, *logger.debug.call_args_list)
    ]
    assert any("INDICATORS |" in line for line in logged)
    for section in ("TENDENCIA", "MOMENTUM", "DIRECAO", "OSCILADORES", "VOLATILIDADE", "ESTRUTURA", "MODELO"):
        assert any(section in line for line in logged)
    osciladores = next(line for line in logged if "OSCILADORES" in line)
    variacao = next(line for line in logged if "VARIACAO" in line)
    assert "ROC" not in osciladores
    assert variacao.count("ROC") == 2 and "\n" not in variacao
    assert sum("DIRECAO" in line for line in logged) == 2
    assert any("INCLINACAO" in line and "spread=" in line for line in logged)
    assert any("AMPLITUDE" in line and "sqz=" in line for line in logged)
    assert any("VELA" in line and "streak=" in line for line in logged)
    assert any("MODELO" in line and "fingerprint=" in line for line in logged)
    decision_log = next(line for line in logged if "LAYA_DECISION |" in line)
    assert "score_call=75.00%" in decision_log
    assert "score_lado=0.75 | conf=0.75" in decision_log

    snap = compute_indicators(candles)
    log_laya_cycle_decision(orch, snap, decision)


@pytest.mark.asyncio
async def test_laya_cycle_skips_when_policy_blocks(monkeypatch):
    candles = _m5_candles(70)
    monkeypatch.setattr("time.time", lambda: candles[-1].epoch + 300)
    logger = MagicMock()
    decision = LayaDecision(
        symbol="R_10",
        direction=TradeDirection.CALL,
        probability=0.501,
        prob_call=0.501,
        prob_put=0.499,
        confidence=0.501,
        latency_ms=20.0,
        indicators={"ema_20": 6560.0},
    )
    instrumentor = MagicMock()
    orch = SimpleNamespace(
        anchor="R_10",
        config={
            "anchor": "R_10",
            "laya": {"skip_policy": {"enabled": True, "min_probability": 0.5025}},
            "orchestrator": {"signature_boundary_seconds": 300},
        },
        state=SimpleNamespace(balance=1000.0, active_contracts={}),
        ws=SimpleNamespace(is_running=True),
        stream=SimpleNamespace(is_synchronized=True, get_closed_candles=lambda sym, g: candles),
        laya=SimpleNamespace(decide=AsyncMock(return_value=decision)),
        trade_handler=SimpleNamespace(fetch_proposal_snapshot=AsyncMock(return_value={"rate": 0.8})),
        risk_manager=SimpleNamespace(pending_loss=0.0),
        executor=SimpleNamespace(execute_laya_order=AsyncMock(return_value=True)),
        business_instrumentor=instrumentor,
        logger=logger,
        running=True,
        is_trading=False,
        _reconciliation_pending=False,
        _cycle_seq=0,
        _active_cycle_id=0,
        _last_processed_epoch=0,
        _last_evaluated_boundary_epoch=0,
        last_data_signature="",
        _last_cluster_cycle_end=0.0,
        _last_cycle_cluster_executed=False,
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.process_redis_settlement_queue",
        AsyncMock(),
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry_guards.get_data_state_signature",
        lambda _o: "sig_1",
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.commit_trading_cycle_data_signature",
        lambda o: setattr(o, "last_data_signature", "sig_1"),
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.mark_bar_processed",
        AsyncMock(side_effect=lambda o, _sym, ep: setattr(o, "_last_processed_epoch", ep)),
    )

    ok = await run_trading_cycle_if_ready(orch)
    assert ok is False
    orch.trade_handler.fetch_proposal_snapshot.assert_not_awaited()
    orch.executor.execute_laya_order.assert_not_awaited()
    logged = [
        call.args[0] % call.args[1:] if len(call.args) > 1 else call.args[0]
        for call in (*logger.info.call_args_list, *logger.debug.call_args_list)
    ]
    assert any("SKIP | R_10 M5" in line for line in logged)
    instrumentor.record_cycle.assert_called_once()


@pytest.mark.asyncio
async def test_laya_cycle_skips_when_payout_below_minimum(monkeypatch):
    candles = _m5_candles(70)
    monkeypatch.setattr("time.time", lambda: candles[-1].epoch + 300)
    logger = MagicMock()
    decision = LayaDecision(
        symbol="R_10",
        direction=TradeDirection.CALL,
        probability=0.55,
        prob_call=0.55,
        prob_put=0.45,
        confidence=0.55,
        latency_ms=20.0,
        indicators={"ema_20": 6560.0},
    )
    instrumentor = MagicMock()
    orch = SimpleNamespace(
        anchor="R_10",
        config={
            "anchor": "R_10",
            "laya": {"execution_mode": "demo_probe", "skip_policy": {"enabled": False}},
            "risk_management": {"params": {"min_payout_rate": 0.75}},
            "orchestrator": {"signature_boundary_seconds": 300},
        },
        state=SimpleNamespace(balance=1000.0, active_contracts={}),
        ws=SimpleNamespace(is_running=True),
        stream=SimpleNamespace(is_synchronized=True, get_closed_candles=lambda sym, g: candles),
        laya=SimpleNamespace(decide=AsyncMock(return_value=decision)),
        trade_handler=SimpleNamespace(fetch_proposal_snapshot=AsyncMock(return_value={"rate": 0.65})),
        risk_manager=SimpleNamespace(pending_loss=0.0),
        executor=SimpleNamespace(execute_laya_order=AsyncMock(return_value=True)),
        business_instrumentor=instrumentor,
        logger=logger,
        running=True,
        is_trading=False,
        _reconciliation_pending=False,
        _cycle_seq=0,
        _active_cycle_id=0,
        _last_processed_epoch=0,
        _last_evaluated_boundary_epoch=0,
        last_data_signature="",
        _last_cluster_cycle_end=0.0,
        _last_cycle_cluster_executed=False,
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.study_evidence", lambda *_: _EVIDENCIA_PROBE
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.process_redis_settlement_queue",
        AsyncMock(),
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry_guards.get_data_state_signature",
        lambda _o: "sig_1",
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.commit_trading_cycle_data_signature",
        lambda o: setattr(o, "last_data_signature", "sig_1"),
    )
    monkeypatch.setattr(
        "src.application.services.orchestrator.trading_cycle_entry.mark_bar_processed",
        AsyncMock(side_effect=lambda o, _sym, ep: setattr(o, "_last_processed_epoch", ep)),
    )

    ok = await run_trading_cycle_if_ready(orch)
    assert ok is False
    orch.executor.execute_laya_order.assert_not_awaited()
    logged = [
        call.args[0] % call.args[1:] if len(call.args) > 1 else call.args[0]
        for call in (*logger.info.call_args_list, *logger.debug.call_args_list)
    ]
    assert any("motivo=payout_baixo(0.65<0.75)" in line for line in logged)
    instrumentor.record_cycle.assert_called_once()


def test_orchestrator_accepts_injected_laya_adapter():
    from src.application.services.orchestrator import Orchestrator

    cfg = {
        "anchor": "R_10",
        "symbols": ["R_10"],
        "trading": {"mode": "demo"},
        "api_config": {"request_timeout_seconds": 30},
        "data_handler": {"buffer_limit": 512, "granularity": 86400, "micro_granularity": 60},
        "laya": {"engine": "laya"},
        "infra": {"enabled": False},
        "risk_management": {"params": {"stake_min": 1.0}},
    }
    custom = SimpleNamespace()
    assert Orchestrator(cfg, laya=custom).laya is custom


@pytest.mark.asyncio
@pytest.mark.parametrize(("periodo", "marcador", "aceito"), [(60, 660, 660), (60, 0, None), (300, 660, None)])
async def test_reinicio_virtual_isola_periodo_e_marcador(monkeypatch, periodo, marcador, aceito):
    """Restaura a sequência e a fronteira apenas quando atribuíveis ao período atual."""
    from src.application.services.orchestrator import orchestrator_state_restore as restore

    dados = {"virtual_loss": {"period_seconds": periodo, "losses": 2}, "virtual_loss_processed_epoch": marcador}
    store = AsyncMock()
    store.load_snapshot.return_value = dados
    store.get_hash.return_value = {}
    orch = SimpleNamespace(state_store=store, config={"data_handler": {"micro_granularity": 60}})
    for nome in ("restore_session_hash", "restore_current_session_targets", "restore_market_signatures"):
        monkeypatch.setattr(restore, nome, AsyncMock())
    await restore.restore_orchestrator_state(orch)
    assert getattr(orch, "_virtual_loss_processed_epoch", None) == aceito
    esperado = VirtualLossState(losses=2, period_seconds=60) if periodo == 60 else None
    assert getattr(orch, "_virtual_loss_state", None) == esperado


def test_corte_virtual_aceita_exatamente_o_score_minimo():
    """Duas perdas consecutivas habilitam a proposta quando o escore alcança 51%."""
    orch = SimpleNamespace(
        _virtual_loss_state=VirtualLossState(losses=2, period_seconds=60),
        config={
            "data_handler": {"micro_granularity": 60},
            "laya": {"virtual_loss": {"enabled": True, "threshold": 2, "demo_min_probability": 0.51}},
        },
    )
    orch.logger = MagicMock()
    decision = SimpleNamespace(probability=0.51, symbol="R_10")
    assert not laya_study_cycle.virtual_loss_blocks_order(orch, decision, SimpleNamespace(epoch=120))
    assert orch.logger.info.call_args.args[1:] == ("R_10", 2, 2, 120)
