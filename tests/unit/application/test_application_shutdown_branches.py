"""Finalização de recursos opcionais e polling interrompido."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import (
    graceful_shutdown as shutdown,
    post_settlement_cycle as post,
    settlement_queue_ops as queue_ops,
    watchdog_service as watchdog,
)


@pytest.mark.asyncio
async def test_shutdown_trata_tarefas_concluidas_e_recursos_parciais(monkeypatch):
    """O fechamento tolera task concluída e servidor sem espera de scrape."""
    done = asyncio.create_task(asyncio.sleep(0))
    await done
    orch = SimpleNamespace(
        _dl_deferred_tasks={"concluida": done, "sentinela": object()},
        _post_settlement_task=SimpleNamespace(done=lambda: False, cancel=MagicMock()),
        config={"telemetry": {"shutdown_scrape_grace_seconds": 0}},
        metrics_server=SimpleNamespace(stop=lambda: None, _server=MagicMock(spec=asyncio.AbstractServer)),
    )
    assert shutdown._orchestrator_owned_tasks(orch) == []
    for name in ("stop_ingestion_watchdog", "cancel_background_tasks", "clear_current_session_redis_keys"):
        monkeypatch.setattr(shutdown, name, AsyncMock())
    await shutdown.close_infrastructure_connections(orch)
    assert orch._infra_shutdown_done


@pytest.mark.asyncio
async def test_cancelamento_ignora_task_atual_e_lista_duplicada(monkeypatch):
    """A tarefa que solicita shutdown nunca cancela a si mesma."""
    current = asyncio.current_task()
    monkeypatch.setattr(shutdown, "_orchestrator_owned_tasks", lambda _: [current])
    monkeypatch.setattr(shutdown.asyncio, "all_tasks", lambda: {current})
    await shutdown._cancel_pending_loop_tasks(SimpleNamespace())


@pytest.mark.asyncio
async def test_shutdown_fast_cancela_placeholder_sem_aguardar(monkeypatch):
    """O caminho rápido tolera tarefa com interface mínima de cancelamento."""
    task = SimpleNamespace(done=lambda: False, cancel=MagicMock())
    orch = SimpleNamespace(_post_settlement_task=task)
    monkeypatch.setattr(shutdown, "cancel_settlement_queue_fast", MagicMock())
    monkeypatch.setattr(shutdown, "_cancel_pending_loop_tasks", AsyncMock())
    monkeypatch.setattr(shutdown, "close_infrastructure_connections", AsyncMock())
    monkeypatch.setattr(shutdown.os, "_exit", MagicMock())
    await shutdown.graceful_shutdown(orch, fast_path=True)
    task.cancel.assert_called_once()


@pytest.mark.asyncio
async def test_slot_poll_existente_e_alinhamento_sem_risco(monkeypatch):
    """A espera existente é reutilizada, e risco ausente usa polling simples."""
    future = asyncio.get_running_loop().create_future()
    orch = SimpleNamespace(_trading_slot_poll_task=future)
    post._ensure_trading_slot_poll(orch, wait_limit=1)
    assert orch._trading_slot_poll_task is future
    delay = AsyncMock()
    monkeypatch.setattr(post, "_poll_delay", delay)
    await post._await_exec_empty_signature_alignment(SimpleNamespace(), 0.1)
    await post._await_exec_empty_signature_alignment(SimpleNamespace(risk_manager=SimpleNamespace(pending_loss=4)), 0.1)
    assert delay.await_count == 2


@pytest.mark.asyncio
async def test_retry_loop_motor_parado_e_contrato_ainda_aberto(monkeypatch):
    """Motor parado termina o loop e contrato ativo aguarda o prazo de recuperação."""
    monkeypatch.setattr(post, "_try_stop_win_fast_path", AsyncMock(return_value=False))
    orch = SimpleNamespace(running=False, state=SimpleNamespace(active_contracts={}))
    await post._run_post_settlement_retry_loop(orch, {}, 0.1)
    orch.running = True
    orch.state.active_contracts[1] = object()

    async def stop(_):
        orch.running = False

    monkeypatch.setattr(post, "_poll_delay", stop)
    recovery = AsyncMock()
    monkeypatch.setattr(post, "_apply_tolerance_window_recovery", recovery)
    await post._run_post_settlement_retry_loop(orch, {}, 0.1)
    recovery.assert_not_awaited()


def test_cancelamento_fila_com_fila_existente_vazia():
    """Uma fila já drenada pode ser cancelada repetidamente."""
    orch = SimpleNamespace(_settlement_queue=asyncio.Queue())
    queue_ops.cancel_settlement_queue_fast(orch)
    assert orch._settlement_worker_task is None


@pytest.mark.asyncio
async def test_watchdog_parado_termina_sem_avaliar():
    """Watchdog de motor parado termina seu loop sem tentar reconexão."""
    instance = watchdog.AetherWatchdog(SimpleNamespace(running=False))
    await instance._run_loop()
    await instance._recover_broker()
    await watchdog.stop_ingestion_watchdog(SimpleNamespace(_ingestion_watchdog=object()))
