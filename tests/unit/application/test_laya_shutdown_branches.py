"""Regressões dos caminhos opcionais de encerramento e pós-liquidação."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import (
    graceful_shutdown as gs,
    post_settlement_cycle as pc,
)


@pytest.mark.asyncio
async def test_encerramento_com_recursos_opcionais(monkeypatch):
    """Recursos de teste sem tarefas reais também encerram sem suspensão."""
    for name in ("stop_ingestion_watchdog", "cancel_background_tasks", "clear_current_session_redis_keys"):
        monkeypatch.setattr(gs, name, AsyncMock())
    task = SimpleNamespace(done=lambda: False, cancel=MagicMock())
    orch = SimpleNamespace(
        _post_settlement_task=task,
        config={"telemetry": {"shutdown_scrape_grace_seconds": 0}},
        metrics_server=SimpleNamespace(stop=lambda: None, _server=MagicMock(spec=asyncio.AbstractServer)),
        _dl_deferred_tasks={"completed": asyncio.current_task(), "unowned": object()},
    )
    await gs.close_infrastructure_connections(orch)
    assert task.cancel.called
    assert gs._orchestrator_owned_tasks(orch) == [asyncio.current_task()]
    monkeypatch.setattr(gs, "_orchestrator_owned_tasks", lambda _: [asyncio.current_task()])
    monkeypatch.setattr(gs.asyncio, "all_tasks", lambda: {asyncio.current_task()})
    await gs._cancel_pending_loop_tasks(orch)
    orch.metrics_server = object()
    orch._infra_shutdown_done = False
    await gs.close_infrastructure_connections(orch)
    monkeypatch.setattr(gs, "_cancel_pending_loop_tasks", AsyncMock())
    monkeypatch.setattr(gs, "close_infrastructure_connections", AsyncMock())
    await gs.graceful_shutdown(orch)


@pytest.mark.asyncio
async def test_pos_liquidacao_aguarda_slot_ja_em_execucao(monkeypatch):
    """Um polling ativo é reutilizado e o loop observa o encerramento."""
    pending = asyncio.create_task(asyncio.sleep(3600))
    orch = SimpleNamespace(
        running=True, is_trading=True, state=SimpleNamespace(active_contracts={}), _trading_slot_poll_task=pending
    )
    pc._ensure_trading_slot_poll(orch, wait_limit=1)
    assert orch._trading_slot_poll_task is pending

    async def stop(_):
        orch.running = False

    monkeypatch.setattr(pc, "_poll_delay", stop)
    monkeypatch.setattr(pc, "_try_stop_win_fast_path", AsyncMock(return_value=False))
    monkeypatch.setattr(pc, "_ensure_trading_slot_poll", lambda *_args, **_kwargs: None)
    orch._trading_slot_poll_task = None
    await pc._run_post_settlement_retry_loop(orch, {}, 0)
    orch.running = True
    orch.state.active_contracts = {1: object()}
    await pc._run_post_settlement_retry_loop(orch, {}, 0)
    await pc._run_post_settlement_retry_loop(orch, {}, 0)
    for risk in (None, SimpleNamespace(pending_loss="legado")):
        orch.risk_manager = risk
        await pc._await_exec_empty_signature_alignment(orch, 0)
    pending.cancel()
    await asyncio.gather(pending, return_exceptions=True)
