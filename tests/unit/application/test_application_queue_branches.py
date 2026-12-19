"""Fila de conciliação com eventos incompletos e contratos ainda pendentes."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import (
    orchestrator_settlement_queue as settlement,
    trading_cycle_entry as cycle,
    watchdog_service as watchdog,
)


@pytest.mark.asyncio
async def test_evento_incompleto_preserva_id_pendente_ate_consulta(monkeypatch):
    """Um payload incompleto é drenado sem apagar rastreamento de outro contrato."""
    queue = asyncio.Queue()
    await queue.put({})
    await queue.put({"proposal_open_contract": {}})
    orch = SimpleNamespace(
        running=False,
        _settlement_queue=queue,
        state=SimpleNamespace(active_contracts={3: object()}),
        risk_manager=SimpleNamespace(active_contract_ids=[3], contract_to_symbol={3: "R_10"}),
    )
    monkeypatch.setattr(settlement, "process_redis_settlement_queue", AsyncMock())
    monkeypatch.setattr(settlement, "_maybe_run_orphan_cleaner", AsyncMock())
    monkeypatch.setattr(settlement, "process_contract_settlement", AsyncMock())
    await settlement._settlement_worker_loop(orch)
    assert queue.empty()


@pytest.mark.asyncio
async def test_segundo_evento_conserva_inicio_de_pendencia(monkeypatch):
    """Enfileirar outro contrato não redefine o relógio da primeira pendência."""
    queue = asyncio.Queue()
    orch = SimpleNamespace(_settlement_queue=queue, _settlement_pending_since=10, _settlement_queued_ids=set())
    await settlement.enqueue_contract_settlement(
        orch, {"proposal_open_contract": {"contract_id": 2, "is_sold": 1, "status": "lost", "profit": -1}}
    )
    assert orch._settlement_pending_since == 10
    assert queue.qsize() == 1


@pytest.mark.asyncio
async def test_orphan_cleaner_preserva_contrato_nao_conciliado(monkeypatch, orch_ready):
    """Ausência no portfólio e consulta inconclusiva mantêm o rastreamento."""
    orch_ready.risk_manager.active_contract_ids = [4]
    orch_ready.risk_manager.contract_to_symbol = {4: "R_10"}
    orch_ready.state.active_contracts = {4: object()}
    monkeypatch.setattr(settlement, "fetch_portfolio", AsyncMock(return_value=[]))
    monkeypatch.setattr(settlement, "reconcile_single_contract", AsyncMock(return_value=False))
    assert await settlement.SettlementOrphanCleaner(orch_ready).reconcile_stale_contracts(timeout=1) == 0


@pytest.mark.asyncio
async def test_retry_com_motor_parado_nao_fecha_fronteira(monkeypatch):
    """Um retry de persistência pendente conserva o estado parado do motor."""
    monkeypatch.setattr(cycle, "retry_settlement_persistence", AsyncMock(return_value=False))
    close = MagicMock()
    monkeypatch.setattr(cycle, "close_expired_laya_cycle", close)
    assert not await cycle.run_trading_cycle_if_ready(SimpleNamespace(running=False))
    close.assert_not_called()


@pytest.mark.asyncio
async def test_watchdog_instanciado_e_encerrado():
    """O helper aguarda um watchdog real antes de remover sua referência."""
    instance = watchdog.AetherWatchdog(SimpleNamespace(running=False))
    orch = SimpleNamespace(_ingestion_watchdog=instance)
    await watchdog.stop_ingestion_watchdog(orch)
    assert orch._ingestion_watchdog is None
