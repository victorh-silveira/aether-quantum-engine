"""Cobertura da reentrada M5 após liberação do contrato anterior."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import trading_cycle_entry


@pytest.mark.asyncio
@pytest.mark.parametrize("idade", [13, 15])
@pytest.mark.parametrize("bloqueio", ["contrato", "reconciliacao", "persistencia"])
async def test_reentrada_m5_apos_liberacao_respeita_fronteira(monkeypatch, idade, bloqueio):
    """O bloqueio inicial preserva a vela, e a janela fecha uma única vez."""
    fronteira = 1_764_000_000
    relogio = fronteira + 1
    monkeypatch.setattr("time.time", lambda: relogio)
    velas = [SimpleNamespace(epoch=fronteira - 300 * atraso) for atraso in range(51, 0, -1)]
    persistir = AsyncMock()
    orch = SimpleNamespace(
        config={
            "laya": {"execution_mode": "shadow", "entry_window_seconds": 15},
            "orchestrator": {"signature_boundary_seconds": 300},
        },
        state=SimpleNamespace(active_contracts={}),
        stream=SimpleNamespace(is_synchronized=True, get_closed_candles=lambda *_: velas),
        ws=SimpleNamespace(is_running=True),
        risk_manager=SimpleNamespace(settled_contract_ids={31}),
        logger=MagicMock(),
        anchor="R_10",
        running=True,
        is_trading=False,
        _cycle_seq=0,
        _last_evaluated_boundary_epoch=0,
        _persist_full_state_unlocked=persistir,
    )
    if bloqueio == "contrato":
        orch.state.active_contracts[31] = object()
    elif bloqueio == "reconciliacao":
        orch._reconciliation_pending = True
    else:
        orch._settlement_persistence_pending = {31}
        persistir.side_effect = OSError("gravação indisponível")
    decisao = AsyncMock(return_value=True)
    for nome, mock in {
        "process_redis_settlement_queue": AsyncMock(),
        "flush_otlp_spans_async": AsyncMock(),
        "mark_bar_processed": AsyncMock(),
        "_execute_laya_cycle": decisao,
    }.items():
        monkeypatch.setattr(trading_cycle_entry, nome, mock)

    assert not await trading_cycle_entry.run_trading_cycle_if_ready(orch)
    assert orch._last_evaluated_boundary_epoch == 0
    decisao.assert_not_awaited()

    orch.state.active_contracts.clear()
    orch._reconciliation_pending = False
    persistir.side_effect = None
    relogio = fronteira + idade
    assert await trading_cycle_entry.run_trading_cycle_if_ready(orch) is (idade < 15)
    assert not await trading_cycle_entry.run_trading_cycle_if_ready(orch)
    assert orch._last_evaluated_boundary_epoch == fronteira
    if idade < 15:
        decisao.assert_awaited_once_with(orch, velas)
    else:
        decisao.assert_not_awaited()
        skips = [chamada for chamada in orch.logger.info.call_args_list if chamada.args[0].startswith("SKIP |")]
        assert len(skips) == 1 and (skips[0].args[0] % skips[0].args[1:]).endswith("motivo=atraso_vela")
    assert persistir.await_count == (2 if bloqueio == "persistencia" else 0)


@pytest.mark.asyncio
async def test_janela_expirada_registra_skip_mesmo_quando_persistencia_segue_pendente(monkeypatch):
    """A indisponibilidade da gravação não suprime a expiração da fronteira."""
    fronteira = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: fronteira + 15)
    orch = SimpleNamespace(
        config={"orchestrator": {"signature_boundary_seconds": 300}},
        anchor="R_10",
        running=True,
        logger=MagicMock(),
        _settlement_persistence_pending={31},
        _persist_full_state_unlocked=AsyncMock(side_effect=OSError("gravação indisponível")),
    )
    fila = AsyncMock()
    monkeypatch.setattr(trading_cycle_entry, "process_redis_settlement_queue", fila)
    assert not await trading_cycle_entry.run_trading_cycle_if_ready(orch)
    assert not await trading_cycle_entry.run_trading_cycle_if_ready(orch)
    assert orch._last_evaluated_boundary_epoch == fronteira
    assert orch._settlement_persistence_pending == {31}
    assert orch._persist_full_state_unlocked.await_count == 2
    fila.assert_not_awaited()
    orch.logger.info.assert_called_once()
