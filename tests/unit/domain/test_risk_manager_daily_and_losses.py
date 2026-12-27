"""Testes de regressao para perdas consecutivas, PnL zero e janela diaria do RiskManager."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

from src.domain.risk.risk_manager import RiskManager
from src.domain.risk.session_risk_brakes import (
    SessionRiskBrakesConfig,
    SessionRiskSnapshot,
    evaluate_session_risk_brakes,
)


def test_consecutive_losses_and_zero_pnl_preservation() -> None:
    """Preserva consecutive_losses e last_loss_epoch em PnL zero e reseta apenas em PnL positivo."""
    rm = RiskManager({"brakes": {"daily_timezone": "America/Sao_Paulo"}})
    rm.set_initial_bankroll(1000.0)

    rm.register_open_contract(1, "R_10", 1.0, opened_at=1_700_000_000.0)
    rm.on_trade_settled(1, -1.0, settled_at=1_700_000_060.0)
    assert rm.consecutive_losses == 1
    assert rm.last_loss_epoch == 1_700_000_060.0

    rm.register_open_contract(2, "R_10", 1.0, opened_at=1_700_000_120.0)
    rm.on_trade_settled(2, 0.0, settled_at=1_700_000_180.0)
    assert rm.consecutive_losses == 1
    assert rm.last_loss_epoch == 1_700_000_060.0

    rm.register_open_contract(3, "R_10", 1.0, opened_at=1_700_000_240.0)
    rm.on_trade_settled(3, 0.78, settled_at=1_700_000_300.0)
    assert rm.consecutive_losses == 0
    assert rm.last_loss_epoch is None


def test_daily_rollover_america_sao_paulo_and_state_roundtrip() -> None:
    """Reinicia contadores diarios na virada em America/Sao_Paulo e preserva no restore_state."""
    rm = RiskManager({"brakes": {"daily_timezone": "America/Sao_Paulo"}})
    before_midnight_brt = datetime(2026, 12, 26, 2, 59, 0, tzinfo=UTC).timestamp()
    after_midnight_brt = datetime(2026, 12, 26, 3, 1, 0, tzinfo=UTC).timestamp()

    rm.ensure_daily_window(before_midnight_brt, bankroll=0.0)
    rm.set_initial_bankroll(1000.0)
    rm.ensure_daily_window(before_midnight_brt, bankroll=1000.0)
    rm.register_open_contract(10, "R_10", 1.0, opened_at=before_midnight_brt)
    rm.register_open_contract(10, "R_10", 1.0, opened_at=before_midnight_brt)
    rm.on_trade_settled(10, -1.0, settled_at=before_midnight_brt + 30.0)
    assert rm.daily_date == "2026-12-25"
    assert rm.daily_opened_trade_count == 1
    assert rm.daily_settled_trade_count == 1
    assert rm.daily_realized_pnl == -1.0

    state = rm.get_state()
    restored = RiskManager()
    restored.restore_state(state)
    assert restored.daily_date == "2026-12-25"
    assert restored.daily_opened_trade_count == 1
    assert restored.consecutive_losses == 1

    restored.ensure_daily_window(after_midnight_brt)
    assert restored.daily_date == "2026-12-26"
    assert restored.daily_opened_trade_count == 0
    assert restored.daily_settled_trade_count == 0
    assert restored.daily_realized_pnl == 0.0
    assert restored.daily_initial_bankroll == 999.0


def test_reset_session_preserves_consecutive_losses_and_corrupted_restore_fails_closed() -> None:
    """Garante que reset_session e reinicio nao burlam cooldown e restore invalido marca state_corrupted."""
    rm = RiskManager({"brakes": {"daily_timezone": "America/Sao_Paulo"}})
    rm.set_initial_bankroll(1000.0)
    for cid, ts in ((1, 1_700_000_060.0), (2, 1_700_000_120.0), (3, 1_700_000_180.0)):
        rm.register_open_contract(cid, "R_10", 1.0, opened_at=ts - 30.0)
        rm.on_trade_settled(cid, -1.0, settled_at=ts)
    rm.reset_session(1000.0)
    assert rm.consecutive_losses == 3
    assert rm.last_loss_epoch == 1_700_000_180.0

    restarted = RiskManager({"brakes": {"daily_timezone": "America/Sao_Paulo"}})
    restarted.restore_state(rm.get_state())
    cfg = SessionRiskBrakesConfig(max_consecutive_losses=3, cooldown_seconds=300.0)
    snap = SessionRiskSnapshot(
        initial_balance=1000.0,
        realized_pnl=0.0,
        peak_pnl=0.0,
        trades_count=0,
        consecutive_losses=restarted.consecutive_losses,
        last_loss_epoch=float(restarted.last_loss_epoch or 0.0),
        now_epoch=1_700_000_240.0,
    )
    assert evaluate_session_risk_brakes(cfg, snap).reason == "risk_consecutive_losses_cooldown"

    for bad_payload in (
        "invalido",
        {"initial_bankroll": True},
        {"initial_bankroll": -10.0},
        {"consecutive_losses": True},
        {"consecutive_losses": -1},
        {"settled_contract_ids": "nao_lista"},
        {"settled_contract_ids": [True]},
        {"settled_contract_ids": [1, 1]},
        {"consecutive_losses": 2, "last_loss_epoch": None},
        {"consecutive_losses": 0, "last_loss_epoch": 100.0},
        {"daily_opened_trade_count": 1, "daily_initial_bankroll": 0.0, "initial_bankroll": 1000.0},
        {"daily_timezone": ""},
        {"daily_date": 123},
        {"daily_date": "data-invalida"},
    ):
        logger = MagicMock()
        bad_rm = RiskManager(logger=logger)
        bad_rm.restore_state(bad_payload)  # type: ignore[arg-type]
        assert bad_rm.state_corrupted is True
        logger.warning.assert_called_once()

    no_log_rm = RiskManager()
    no_log_rm.restore_state("invalido")  # type: ignore[arg-type]
    assert no_log_rm.state_corrupted is True
    no_log_rm.restore_state({"initial_bankroll": -1.0})
    assert no_log_rm.state_corrupted is True


def test_day_rollover_with_contract_opened_before_midnight_sp():
    """Contrato aberto antes da meia-noite SP e liquidado apos virada preserva contabilidade."""
    rm = RiskManager({"brakes": {"daily_timezone": "America/Sao_Paulo"}})
    rm.set_initial_bankroll(1000.0)
    before_midnight = 1_700_016_000.0  # 2023-11-14 23:40:00-03:00
    after_midnight = before_midnight + 2400.0  # 2023-11-15 00:20:00-03:00
    rm.ensure_daily_window(before_midnight)
    rm.register_open_contract(999, "R_10", 1.0, opened_at=before_midnight)
    assert rm.daily_opened_trade_count == 1
    rm.ensure_daily_window(after_midnight)
    assert rm.daily_opened_trade_count == 0
    rm.on_trade_settled(999, 12.0, settled_at=after_midnight)
    assert rm.daily_realized_pnl == 12.0
    assert 999 in rm.settled_contract_ids
