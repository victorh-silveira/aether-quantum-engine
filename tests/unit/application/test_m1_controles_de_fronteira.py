"""Regressões de assinatura, retomada e bloqueios da fronteira M1."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import (
    orchestrator_data_signature as assinatura,
    post_settlement_cycle as pos,
    settlement_queue_ops as fila,
    trading_cycle_entry_guards as guardas,
    warm_up_buffer_guard as aquecimento,
)


def test_assinatura_identifica_periodo_e_origem_da_serie():
    """Identifica a fronteira M1 e o horizonte macro usado pelo stream."""
    vela = SimpleNamespace(epoch=600)
    stream = SimpleNamespace(micro_candles={"R_10": [vela]}, macro_candles={}, macro_granularity=900)
    orch = SimpleNamespace(stream=stream, symbols=["R_10"], config={"data_handler": {"micro_granularity": 60}})
    assert assinatura.get_data_state_signature(orch, now=665) == "m1b:660;m1:R_10@600;p900:"
    orch.config = None
    assert assinatura.resolve_signature_boundary_seconds(orch) == assinatura.DEFAULT_SIGNATURE_BOUNDARY_SECONDS


@pytest.mark.asyncio
async def test_bloqueio_e_retomada_de_um_motor_sem_fila():
    """Limpa cooldown vencido e encerra o aquecimento antes de retornar."""
    orch = SimpleNamespace(running=False, _cooldown_until=1, logger=MagicMock())
    assert guardas.trading_cycle_block_reason(orch) == "motor_parado"
    assert guardas.check_and_clear_boundary_cooldown(orch)
    fila.cancel_settlement_queue_fast(orch)
    assert orch._settlement_worker_task is None
    assert await aquecimento.await_stream_warm_up_gate(orch)
    orch._stream_warmed_up_at = 10
    aquecimento.log_warm_up_guard_suspension(orch)
    aquecimento.log_warm_up_guard_suspension(orch)
    orch.logger.info.assert_called_once()


@pytest.mark.asyncio
async def test_pos_liquidacao_sem_task_corrente(monkeypatch):
    """Encerra o stop-win mesmo quando o callback não tem tarefa proprietária."""
    monkeypatch.setattr(pos, "_try_stop_win_fast_path", AsyncMock(return_value=True))
    monkeypatch.setattr(pos.asyncio, "current_task", lambda: None)
    await pos.run_post_settlement_breath_and_cycle(SimpleNamespace())
