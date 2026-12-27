"""Regressões para estado parcial e fronteiras operacionais do estudo."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.application.services.orchestrator import (
    orchestrator_persistence as persistence,
    trading_cycle_entry as cycle,
)
from src.application.services.orchestrator.orchestrator_state_session import restore_session_hash
from src.application.services.orchestrator.reconnect_cycle_release import release_trading_cycle_after_reconnect
from src.application.services.orchestrator.ws_study_account import reset_empty_demo_balance


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    [
        "initial_balance",
        "current_balance",
        "daily_stop_win_target",
        "total_trades_today",
        "stop_win_triggered",
        "outro",
    ],
)
@pytest.mark.parametrize("risk", [True, False])
async def test_restore_de_hash_parcial_preserva_campos_ausentes(field, risk):
    """Restaura sessões parciais sem exigir todos os campos históricos."""
    state = SimpleNamespace(
        initial_balance=0, current_balance=0, daily_stop_win_target=0, total_trades_today=0, stop_win_triggered=False
    )
    orch = SimpleNamespace(state_mgr=SimpleNamespace(state=state))
    if risk:
        orch.risk_manager = SimpleNamespace()
    value = "false" if field == "stop_win_triggered" else "1"
    store = SimpleNamespace(get_hash=AsyncMock(return_value={field: value}))
    await restore_session_hash(orch, store)
    if field != "outro":
        assert getattr(state, field) == (False if field == "stop_win_triggered" else 1)
    assert state.initial_balance == (1 if field == "initial_balance" else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("signature", ["", "assinatura"])
@pytest.mark.parametrize("mirror", [False, True])
async def test_snapshot_parcial_sem_gravador_secundario(monkeypatch, signature, mirror):
    """A escrita principal funciona sem espelho e sem assinatura de mercado."""
    monkeypatch.setattr(persistence, "get_data_state_signature", lambda _: signature)
    monkeypatch.setattr(persistence, "session_hash_payload", lambda _: {})
    monkeypatch.setattr(persistence, "persist_session_hash", AsyncMock())
    sync = AsyncMock()
    monkeypatch.setattr(persistence, "sync_market_signature", sync)
    orch = SimpleNamespace(
        state=SimpleNamespace(get_state=AsyncMock(return_value={}), balance=10),
        risk_manager=SimpleNamespace(total_session_profit=0, get_state=lambda: {}),
        state_store=SimpleNamespace(save_snapshot=AsyncMock()),
        persistence=object(),
        state_mgr=SimpleNamespace(mirror_balance=MagicMock()) if mirror else object(),
    )
    await persistence.persist_full_state_unlocked(orch)
    assert sync.await_count == bool(signature)
    orch.state_store.save_snapshot.assert_awaited_once()
    if mirror:
        orch.state_mgr.mirror_balance.assert_called_once_with(10)


@pytest.mark.asyncio
async def test_reset_demo_com_saldo_ainda_zerado_nao_reabre_sessao():
    """O endpoint sem saldo novo preserva a sessão original."""
    session = SimpleNamespace(balance=0, account_id="demo")
    auth = SimpleNamespace(
        mode="demo",
        rest_client=lambda: SimpleNamespace(_request=lambda *_: {"data": {"balance": 0}}),
        open_trading_session=AsyncMock(),
    )
    orch = SimpleNamespace(config={}, auth=auth, logger=MagicMock())
    assert await reset_empty_demo_balance(orch, session) is session
    auth.open_trading_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_reconexao_sem_logger_preserva_liberacao_do_ciclo():
    """A barreira de aquecimento independe de um logger opcional."""
    orch = SimpleNamespace(config={})
    release_trading_cycle_after_reconnect(orch)
    assert orch._last_processed_epoch == 0 and orch._last_evaluated_boundary_epoch == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["atraso", "filtro", "cotacao", "payout", "stake", "expirou"])
async def test_vetos_do_ciclo_funcionam_sem_instrumentador(monkeypatch, outcome):
    """Cada veto deve encerrar a decisão mesmo com telemetria opcional ausente."""
    from src.domain.features.schema import LEGACY_TO_SEMANTIC
    from src.domain.models.laya_decision import LayaDecision
    from src.domain.models.trade import TradeDirection
    from src.infrastructure.handlers.trade_handler_errors import SignalExpiredError
    from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence

    boundary = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: boundary + (16 if outcome == "atraso" else 1))
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.65, 0.65, 0.35, 0.65, 1, {})
    snapshot = SimpleNamespace(to_dict=lambda: dict.fromkeys(LEGACY_TO_SEMANTIC, 1.0), atr_14=1)
    monkeypatch.setattr(cycle, "compute_indicators", lambda *_: snapshot)
    monkeypatch.setattr(cycle.laya_cycle_audit, "apply_demo_decision_policy", lambda *a: (decision, None))
    monkeypatch.setattr(cycle, "log_laya_cycle_decision", MagicMock())
    monkeypatch.setattr(cycle, "log_laya_cycle_sizing", MagicMock())
    monkeypatch.setattr(
        cycle, "evaluate_laya_skip", lambda *a, **k: SimpleNamespace(should_skip=outcome == "filtro", reason="filtro")
    )
    evidence = LayaStudyEvidence("estudo", "demo", "modelo", "demo_probe")
    monkeypatch.setattr(cycle, "study_evidence", lambda *_: evidence)
    quote = AsyncMock(return_value=SimpleNamespace(stake=0 if outcome == "stake" else 1, edge=0, payout_rate=0.78))
    if outcome == "cotacao":
        quote.side_effect = cycle.PreliminaryQuoteUnavailableError()
    monkeypatch.setattr(cycle, "quote_laya_sizing", quote)
    orch = SimpleNamespace(
        config={
            "laya": {"execution_mode": "demo_probe"},
            "risk_management": {"params": {"min_payout_rate": 0.9 if outcome == "payout" else 0}},
        },
        anchor="R_10",
        logger=MagicMock(),
        laya=SimpleNamespace(decide=AsyncMock(return_value=decision)),
        state=SimpleNamespace(balance=100),
        executor=SimpleNamespace(execute_laya_order=AsyncMock(side_effect=SignalExpiredError())),
    )
    if outcome == "filtro":
        orch.business_instrumentor = SimpleNamespace(record_inference_radar=MagicMock(), record_cycle=MagicMock())
    candles = [SimpleNamespace(epoch=boundary - 300, close=100)]
    assert not await cycle._execute_laya_cycle(orch, candles)
    assert orch.executor.execute_laya_order.await_count == (outcome == "expirou")
