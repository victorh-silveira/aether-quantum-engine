"""Testes unitarios do guarda de freios de risco integrado ao orquestrador."""

from types import SimpleNamespace

from src.application.services.orchestrator.risk_brakes_guard import (
    build_risk_brakes_config,
    build_risk_snapshot,
    evaluate_orchestrator_risk_brakes,
    risk_brakes_block_reason,
)


def _make_orch(
    *,
    brakes: dict | None = None,
    pnl: float = 0.0,
    peak: float = 0.0,
    trades: int = 0,
    losses: int = 0,
    last_loss_epoch: float = 0.0,
    reconciliation_pending: bool = False,
    data_gap_active: bool = False,
    stale_quote: bool = False,
):
    """Cria stub enxuto de orquestrador para validar os freios."""
    risk_cfg = {} if brakes is None else {"brakes": brakes}
    return SimpleNamespace(
        config={"risk_management": risk_cfg},
        state=SimpleNamespace(balance=1000.0, initial_balance=1000.0),
        risk_manager=SimpleNamespace(
            initial_bankroll=1000.0,
            total_session_profit=pnl,
            peak_session_profit=peak,
            session_trade_count=trades,
            consecutive_losses=losses,
            last_loss_epoch=last_loss_epoch,
        ),
        _reconciliation_pending=reconciliation_pending,
        _data_gap_active=data_gap_active,
        _stale_quote_active=stale_quote,
    )


def test_build_config_defaults_and_values():
    """Valida leitura padrao e preenchimento explicito de limites."""
    default = build_risk_brakes_config(None)
    assert default.stop_loss_pct == 0.0
    assert default.kill_switch_active is False

    custom = build_risk_brakes_config(
        {
            "risk_management": {
                "brakes": {
                    "stop_loss_pct": 0.02,
                    "max_drawdown_pct": 0.03,
                    "max_trades_per_session": 10,
                    "max_consecutive_losses": 2,
                    "cooldown_seconds": 120.0,
                    "kill_switch_active": True,
                }
            }
        }
    )
    assert custom.stop_loss_pct == 0.02
    assert custom.max_drawdown_pct == 0.03
    assert custom.max_trades_per_session == 10
    assert custom.max_consecutive_losses == 2
    assert custom.cooldown_seconds == 120.0
    assert custom.kill_switch_active is True


def test_disabled_or_missing_brakes_do_not_block():
    """Nao bloqueia quando o bloco brakes esta ausente ou desativado."""
    assert risk_brakes_block_reason(_make_orch(brakes=None)) is None
    assert risk_brakes_block_reason(_make_orch(brakes={"enabled": False, "kill_switch_active": True})) is None


def test_enabled_brakes_allow_and_block():
    """Permite entrada valida e bloqueia stop-loss, drawdown, trades, cooldown e kill-switch."""
    ok_orch = _make_orch(
        brakes={
            "enabled": True,
            "stop_loss_pct": 0.02,
            "max_drawdown_pct": 0.03,
            "max_trades_per_session": 5,
            "max_consecutive_losses": 3,
            "cooldown_seconds": 300.0,
        }
    )
    assert risk_brakes_block_reason(ok_orch, now_epoch=1000.0) is None
    assert evaluate_orchestrator_risk_brakes(ok_orch, now_epoch=1000.0).allowed is True

    stop_orch = _make_orch(brakes={"enabled": True, "stop_loss_pct": 0.02}, pnl=-20.0)
    assert risk_brakes_block_reason(stop_orch, now_epoch=1000.0) == "stop_loss_sessao"

    dd_orch = _make_orch(brakes={"enabled": True, "max_drawdown_pct": 0.03}, pnl=-10.0, peak=25.0)
    assert risk_brakes_block_reason(dd_orch, now_epoch=1000.0) == "drawdown_maximo"

    kill_orch = _make_orch(brakes={"enabled": True, "kill_switch_active": True})
    assert risk_brakes_block_reason(kill_orch, now_epoch=1000.0) == "kill_switch_ativo"

    gap_orch = _make_orch(brakes={"enabled": True}, data_gap_active=True)
    assert risk_brakes_block_reason(gap_orch, now_epoch=1000.0) == "lacuna_dados"

    snap = build_risk_snapshot(ok_orch, now_epoch=123.0)
    assert snap.now_epoch == 123.0
    assert build_risk_snapshot(ok_orch).now_epoch > 0.0

    from src.application.services.orchestrator.trading_cycle_entry_guards import trading_cycle_block_reason

    assert trading_cycle_block_reason(kill_orch) == "kill_switch_ativo"
