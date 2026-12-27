"""Testes de regressao para perdas consecutivas, PnL zero e janela diaria do RiskManager."""

from __future__ import annotations

from datetime import UTC, datetime

from src.domain.risk.risk_manager import RiskManager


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
    """Garante que reset_session nao burla cooldown e restore invalido marca state_corrupted."""
    rm = RiskManager({"brakes": {"daily_timezone": "America/Sao_Paulo"}})
    rm.set_initial_bankroll(1000.0)
    rm.register_open_contract(1, "R_10", 1.0, opened_at=1_700_000_000.0)
    rm.on_trade_settled(1, -1.0, settled_at=1_700_000_060.0)
    rm.reset_session(1000.0)
    assert rm.consecutive_losses == 1
    assert rm.last_loss_epoch == 1_700_000_060.0

    for bad_payload in (
        "invalido",
        {"initial_bankroll": True},
        {"initial_bankroll": -10.0},
        {"consecutive_losses": True},
        {"consecutive_losses": -1},
        {"settled_contract_ids": "nao_lista"},
        {"settled_contract_ids": [True]},
        {"daily_timezone": ""},
        {"daily_date": 123},
        {"daily_date": "data-invalida"},
    ):
        bad_rm = RiskManager()
        bad_rm.restore_state(bad_payload)  # type: ignore[arg-type]
        assert bad_rm.state_corrupted is True
