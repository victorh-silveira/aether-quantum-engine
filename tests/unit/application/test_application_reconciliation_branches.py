"""Conciliação sem recuperação e cadência sem nova vela."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.infra_timing_config import resolve_history_fetch_config
from src.application.services.orchestrator import (
    Orchestrator,
    engine_session,
    execution_settlement as execution,
    laya_cycle_audit,
    orchestrator_data_signature as signature,
    settlement_backfill as backfill,
    watchdog_service as watchdog,
)
from src.application.services.orchestrator.execution_orders import place_order
from src.domain.models.trade import TradeDirection
from src.infrastructure.handlers.trade_handler_errors import PurchaseOutcomeUnknownError, SpotSlippageVetoError


def test_bootstrap_bollinger_sem_inversao_global(tmp_path, monkeypatch):
    """Um experimento Bollinger demo pode iniciar sem inversão global."""
    path = tmp_path / "settings.json"
    config = {"trading": {"mode": "demo"}, "laya": {"minority_bollinger_demo_max": 0.8}}
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(engine_session.os, "chdir", lambda _: None)
    monkeypatch.setattr(engine_session, "repo_path", lambda *_: path)
    monkeypatch.setattr(engine_session, "setup_logger", MagicMock())
    result, _ = engine_session.load_engine_config()
    assert result == config


def test_consenso_vetado_sem_instrumentador(monkeypatch):
    """O veto de consenso independe da presença de métricas."""
    monkeypatch.setattr(laya_cycle_audit, "bollinger_consensus", lambda *a, **k: (None, "conflito"))
    monkeypatch.setattr(laya_cycle_audit, "log_laya_cycle_decision", MagicMock())
    monkeypatch.setattr(laya_cycle_audit, "log_shadow_decision", MagicMock())
    orch = SimpleNamespace(
        config={"trading": {"mode": "demo"}, "laya": {"bollinger_consensus_demo_x": 0.2}}, logger=MagicMock()
    )
    assert laya_cycle_audit.apply_demo_decision_policy(
        orch,
        "R_10",
        SimpleNamespace(bollinger_pct_b=0.5),
        SimpleNamespace(direction=SimpleNamespace(name="CALL"), margin_pp=1),
        300,
    ) == (None, 0.2)


def test_shortcode_incompleto_nao_inventa_rotulo():
    """Campos vazios e prefixos desconhecidos permanecem sem atribuição."""
    assert backfill._extract_underlying_from_row({"shortcode": "CALL__"}) == "CALL__"
    assert backfill._extract_contract_type_from_row({"shortcode": "UNKNOWN_R_10"}) is None
    assert resolve_history_fetch_config({"outro": 1})["chunk"] > 0
    assert (
        signature.resolve_signature_boundary_seconds(
            SimpleNamespace(config={"orchestrator": {"cycle_interval_seconds": 300}})
        )
        == 300
    )
    assert (
        signature.resolve_signature_boundary_seconds(
            SimpleNamespace(config={"orchestrator": {"signature_boundary_seconds": "invalido"}})
        )
        == 180
    )


@pytest.mark.asyncio
async def test_backfill_tres_paginas_sem_contrato_preserva_pendencia(monkeypatch):
    """A paginação completa sem contrato mantém o resultado desconhecido."""
    monkeypatch.setattr(backfill, "query_profit_table", AsyncMock(return_value=[{"contract_id": 99}]))
    orch = SimpleNamespace(
        config={"orchestrator": {"execution": {"settlement_profit_table_limit": 1}}},
        ws=SimpleNamespace(is_running=True),
    )
    assert not await backfill.backfill_contract_from_profit_table(orch, 1)


@pytest.mark.asyncio
async def test_poc_pendente_nao_repete_log_antes_de_sessenta_segundos(monkeypatch):
    """A consulta pendente mantém o contrato aberto e limita logs repetidos."""
    monkeypatch.setattr(backfill, "fetch_open_contract", AsyncMock(return_value=None))
    monkeypatch.setattr(backfill, "backfill_contract_from_profit_table", AsyncMock(return_value=False))
    monkeypatch.setattr(backfill.time, "monotonic", lambda: 100)
    orch = SimpleNamespace(
        config={},
        ws=SimpleNamespace(is_running=True),
        state=SimpleNamespace(active_contracts={1: SimpleNamespace(expiry_time=1)}),
        _settlement_pending_log_at={1: 90},
    )
    assert not await backfill._query_contract_outcome(orch, 1)
    assert orch._settlement_pending_log_at[1] == 90


@pytest.mark.asyncio
async def test_stagnacao_sem_recuperacao_preserva_contrato(monkeypatch):
    """Backfill sem liquidação continua esperando a confirmação oficial."""
    monkeypatch.setattr(execution, "backfill_pending_contracts", AsyncMock(return_value=0))
    monkeypatch.setattr(execution, "_settlement_poll_delay", AsyncMock())
    manager = SimpleNamespace(
        orch=SimpleNamespace(
            ws=SimpleNamespace(is_running=True), risk_manager=SimpleNamespace(active_contract_ids=[1])
        ),
        logger=MagicMock(),
    )
    assert await execution._handle_stagnant_settlement(manager, 0.1, 1, 1) == "continue"


@pytest.mark.asyncio
async def test_callbacks_sem_novo_intervalo_nao_executam_ciclo(monkeypatch):
    """O relógio e o ciclo ocupado bloqueiam disparos redundantes."""
    monkeypatch.setattr("time.time", lambda: 1000)
    orch = SimpleNamespace(
        _last_cluster_cycle_end=999,
        config={},
        _last_idle_watchdog_attempt=999,
        _last_interval_cycle_check=1000,
        _run_trading_cycle_if_ready=AsyncMock(),
        running=False,
        is_trading=False,
    )
    await Orchestrator._tick_idle_cycle_watchdog(orch)
    await Orchestrator._tick_interval_cycle_if_due(orch)
    await Orchestrator._on_candle(orch, None)
    orch.running, orch.is_trading = True, True
    await Orchestrator._on_candle(orch, None)
    orch._run_trading_cycle_if_ready.assert_not_awaited()


@pytest.mark.asyncio
async def test_watchdog_conectado_com_tick_atual_conserva_estado():
    """A observação recente dispensa recuperação quando o watchdog já está saudável."""
    orch = SimpleNamespace(
        running=True,
        ws=SimpleNamespace(is_running=True),
        stream=SimpleNamespace(
            is_synchronized=True,
            tick_buffer=SimpleNamespace(last_tick_monotonic=lambda: asyncio.get_running_loop().time()),
        ),
        logger=MagicMock(),
    )
    watch = watchdog.AetherWatchdog(orch)
    await watch._evaluate()
    assert watch.state == watchdog.WatchdogState.HEALTHY


@pytest.mark.asyncio
async def test_reconciliacao_cancelada_remove_consulta_pendente(monkeypatch):
    """O cancelamento da consulta oficial não deixa uma entrada órfã em memória."""
    entered = asyncio.Event()

    async def pending(*_):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(backfill, "_query_contract_outcome", pending)
    orch = SimpleNamespace(risk_manager=SimpleNamespace(settled_contract_ids=set()))
    waiting = asyncio.create_task(backfill.reconcile_single_contract(orch, 5))
    await entered.wait()
    orch._contract_reconcile_tasks[5].cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert not orch._contract_reconcile_tasks


@pytest.mark.asyncio
async def test_watchdog_tick_faltante_apos_fim_da_carencia():
    """A ausência de ticks após carência segue para a recuperação do stream."""
    orch = SimpleNamespace(
        running=True,
        ws=SimpleNamespace(is_running=True),
        _stream_ready_mono=1,
        stream=SimpleNamespace(is_synchronized=True, tick_buffer=SimpleNamespace(last_tick_monotonic=lambda: 0)),
    )
    watch = watchdog.AetherWatchdog(orch)
    watch._recover_stale_stream = AsyncMock()
    await watch._evaluate()
    watch._recover_stale_stream.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [SpotSlippageVetoError("spot"), PurchaseOutcomeUnknownError("ack")])
async def test_falha_de_ordem_sem_contexto_laya_preserva_resultado(error):
    """Veto e compra incerta funcionam mesmo sem telemetria ou contexto de estudo."""
    orch = SimpleNamespace(config={}, trade_handler=SimpleNamespace(buy_with_parameters=AsyncMock(side_effect=error)))
    if isinstance(error, PurchaseOutcomeUnknownError):
        with pytest.raises(PurchaseOutcomeUnknownError):
            await place_order(SimpleNamespace(orch=orch), "R_10", TradeDirection.CALL, 1)
    else:
        assert await place_order(SimpleNamespace(orch=orch), "R_10", TradeDirection.CALL, 1) is None


@pytest.mark.asyncio
async def test_ordem_sem_runtime_e_rastreamento_spot_opcional():
    """Um instrumentador mínimo registra execução sem métricas específicas do runtime."""
    contract = SimpleNamespace(contract_id=1, buy_price=1, payout=1.8, entry_spot=None)
    orch = SimpleNamespace(
        config={},
        trade_handler=SimpleNamespace(buy_with_parameters=AsyncMock(return_value=contract)),
        trading_transport="rest",
        risk_manager=SimpleNamespace(contract_to_symbol={}),
        business_instrumentor=SimpleNamespace(record_cycle=MagicMock()),
        _pending_exec_spot=object(),
    )
    assert (
        await place_order(SimpleNamespace(orch=orch), "R_10", TradeDirection.CALL, 1, metrics={"candle_close": 100})
        is contract
    )
    orch.business_instrumentor.record_cycle.assert_called_once()
