"""Contratos de fronteira para recursos opcionais e restauração parcial."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.infra_timing_config import resolve_history_fetch_config, resolve_stream_reconnect_config
from src.application.services.orchestrator import (
    orchestrator_data_signature as signatures,
    orchestrator_run_loop as run_loop,
    orchestrator_state_restore as restore,
    settlement_outcome as outcome,
    warm_up_buffer_guard as warmup,
)
from src.application.services.orchestrator.execution_settlement import run_settlement_watch
from src.application.services.orchestrator.orchestrator_atomic_state import orchestrator_balance_snapshot
from src.application.services.orchestrator.post_settlement_resilience import clear_post_settlement_polling_state
from src.application.services.orchestrator.session_target_bootstrap import restore_current_session_targets
from src.application.services.orchestrator.settlement_audit import mark_ws_offline
from src.application.services.quant_metrics_collector import QuantMetricsCollector


def test_configuracao_parcial_e_metricas_sem_saldo_inicial():
    """Defaults e métricas aceitam inicialização sem todas as superfícies opcionais."""
    assert resolve_stream_reconnect_config({"outro": 1})["max_attempts"] > 0
    assert resolve_history_fetch_config(None)["chunk"] > 0
    assert orchestrator_balance_snapshot(SimpleNamespace(state_mgr=object(), state=SimpleNamespace(balance=5))) == 5
    clear_post_settlement_polling_state(SimpleNamespace())
    mark_ws_offline(None)
    collector = QuantMetricsCollector()
    collector.record_trade_outcome(predicted_prob=0.5, is_win=False, profit_usd=-1)
    collector.reset()
    assert collector.get_summary()["current_balance"] == 0


def test_assinatura_descarta_ticks_invalidos_e_relogios_antigos(monkeypatch):
    """Ticks inválidos e assinaturas antigas recorrem ao relógio local."""
    monkeypatch.setattr(signatures.time, "time", lambda: 1000)
    for buffer in (
        object(),
        SimpleNamespace(latest_tick_epoch=lambda _: None),
        SimpleNamespace(latest_tick_epoch=lambda _: 1),
    ):
        orch = SimpleNamespace(stream=SimpleNamespace(tick_buffer=buffer), symbols=["R_10"], _last_epoch=1)
        assert signatures._resolve_now(None, orch) == 1000
    assert signatures._resolve_now(None) == 1000
    assert (
        signatures.resolve_signature_boundary_seconds(
            SimpleNamespace(
                config={"pullback_strategy": {"enabled": False}, "orchestrator": {"cycle_interval_seconds": 1}}
            )
        )
        == 180
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot", [None, {"risk": None}, {"risk": {}, "total_session_profit": 2}])
async def test_restore_snapshot_parcial_nao_sobrescreve_bootstrap(monkeypatch, snapshot):
    """Restaura assinaturas mesmo sem risco e conserva o lucro já inicializado."""
    monkeypatch.setattr(restore, "restore_session_hash", AsyncMock())
    monkeypatch.setattr(restore, "restore_current_session_targets", AsyncMock())
    monkeypatch.setattr(restore, "restore_market_signatures", AsyncMock())
    orch = SimpleNamespace(
        state_store=SimpleNamespace(
            load_snapshot=AsyncMock(return_value=snapshot), get_hash=AsyncMock(return_value={})
        ),
        risk_manager=SimpleNamespace(total_session_profit=10),
        _session_targets_bootstrapped=True,
    )
    await restore.restore_orchestrator_state(orch)
    assert orch.risk_manager.total_session_profit == 10


@pytest.mark.asyncio
async def test_alvo_ausente_preserva_saldo_de_sessao():
    """A chave opcional de alvo pode faltar durante a restauração."""
    orch = SimpleNamespace(
        _session_targets_bootstrapped=True,
        state_store=SimpleNamespace(get_string=AsyncMock(side_effect=["100", None])),
        state_mgr=SimpleNamespace(state=SimpleNamespace()),
        risk_manager=SimpleNamespace(),
    )
    await restore_current_session_targets(orch)
    assert orch.risk_manager.initial_bankroll == 100


@pytest.mark.asyncio
async def test_loop_com_servidor_sincrono_aborta_no_setup(monkeypatch):
    """O servidor de métricas síncrono não precisa produzir uma coroutine."""
    monkeypatch.setattr(run_loop, "setup_session", AsyncMock(return_value=False))
    orch = SimpleNamespace(metrics_server=SimpleNamespace(start=lambda: None), logger=MagicMock())
    await run_loop.run_orchestrator_main_loop(orch)
    orch.logger.critical.assert_called_once()


@pytest.mark.asyncio
async def test_watch_de_liquidacao_com_motor_parado(monkeypatch):
    """Um acompanhamento concluído não agenda ciclo em motor parado."""
    monkeypatch.setattr("src.application.services.orchestrator.execution_settlement.wait_for_settlement", AsyncMock())
    orch = SimpleNamespace(
        running=False, state=SimpleNamespace(active_contracts={}), schedule_trading_cycle_after_settlement=MagicMock()
    )
    await run_settlement_watch(SimpleNamespace(orch=orch))
    orch.schedule_trading_cycle_after_settlement.assert_not_called()


@pytest.mark.asyncio
async def test_warmup_sem_logger_expira_com_waiver(monkeypatch):
    """A ausência de logger não interfere na liberação após timeout sem ticks."""
    monkeypatch.setattr(warmup, "stream_warm_up_active", lambda _: True)
    monkeypatch.setattr(warmup, "_tick_buffer_has_live_data", lambda *a, **k: False)
    orch = SimpleNamespace()
    assert await warmup.await_stream_warm_up_gate(orch, timeout=0)
    assert orch._warm_up_waiver_applied is True


@pytest.mark.parametrize("increment,logger", [(False, True), (True, False), (True, True)])
def test_sync_sem_pnl_numerico_ou_operacoes(increment, logger):
    """A sincronização conserva lucro quando risco não oferece número válido."""
    state = SimpleNamespace(current_balance=0, initial_balance=100, total_trades_today=0)
    manager = type("StateManager", (), {})()
    manager.state, manager.check_session_limits, manager.save_state = state, lambda: False, MagicMock()
    orch = SimpleNamespace(
        state_mgr=manager, state=SimpleNamespace(balance=100), risk_manager=SimpleNamespace(total_session_profit=None)
    )
    if logger:
        orch.logger = MagicMock()
    assert outcome.sync_state_manager_session(orch, increment_trades=increment) is False
    assert state.total_trades_today == int(increment)
