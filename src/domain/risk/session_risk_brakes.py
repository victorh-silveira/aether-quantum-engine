"""Freios puros de risco de sessao, drawdown, cooldown e kill-switch."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class SessionRiskBrakesConfig:
    """Limites imutaveis de protecao contra perda, variancia e falhas operacionais."""

    stop_loss_pct: float = 0.02
    max_drawdown_pct: float = 0.03
    max_trades_per_session: int = 40
    max_daily_loss_pct: float = 0.02
    max_trades_per_day: int = 40
    max_consecutive_losses: int = 3
    cooldown_seconds: float = 300.0
    max_quote_age_decision_seconds: float = 2.0
    max_quote_age_send_seconds: float = 3.0
    max_tick_age_seconds: float = 2.0
    max_future_clock_skew_seconds: float = 1.0
    required_candles: int = 250
    kill_switch_active: bool = False
    kill_switch_unavailable: bool = False

    def __post_init__(self) -> None:
        """Valida faixas seguras de todos os freios de sessao e diarios."""
        if not (isfinite(self.stop_loss_pct) and 0.0 <= self.stop_loss_pct <= 0.25):
            raise ValueError("stop_loss_pct deve estar no intervalo [0.0, 0.25]")
        if not (isfinite(self.max_drawdown_pct) and 0.0 <= self.max_drawdown_pct <= 0.25):
            raise ValueError("max_drawdown_pct deve estar no intervalo [0.0, 0.25]")
        if not (isfinite(self.max_daily_loss_pct) and 0.0 <= self.max_daily_loss_pct <= 0.25):
            raise ValueError("max_daily_loss_pct deve estar no intervalo [0.0, 0.25]")
        if self.max_trades_per_session < 0:
            raise ValueError("max_trades_per_session nao pode ser negativo")
        if self.max_trades_per_day < 0:
            raise ValueError("max_trades_per_day nao pode ser negativo")
        if self.max_consecutive_losses < 0:
            raise ValueError("max_consecutive_losses nao pode ser negativo")
        if not (isfinite(self.cooldown_seconds) and self.cooldown_seconds >= 0.0):
            raise ValueError("cooldown_seconds nao pode ser negativo ou nao finito")
        if not (isfinite(self.max_quote_age_decision_seconds) and self.max_quote_age_decision_seconds >= 0.0):
            raise ValueError("max_quote_age_decision_seconds nao pode ser negativo ou nao finito")
        if not (isfinite(self.max_quote_age_send_seconds) and self.max_quote_age_send_seconds >= 0.0):
            raise ValueError("max_quote_age_send_seconds nao pode ser negativo ou nao finito")
        if not (isfinite(self.max_tick_age_seconds) and self.max_tick_age_seconds >= 0.0):
            raise ValueError("max_tick_age_seconds nao pode ser negativo ou nao finito")
        if not (isfinite(self.max_future_clock_skew_seconds) and self.max_future_clock_skew_seconds >= 0.0):
            raise ValueError("max_future_clock_skew_seconds nao pode ser negativo ou nao finito")
        if self.required_candles < 1:
            raise ValueError("required_candles deve ser >= 1")


@dataclass(frozen=True, slots=True)
class SessionRiskSnapshot:
    """Estado financeiro instantaneo da sessao e do dia usado pelos freios de risco."""

    initial_balance: float
    realized_pnl: float
    peak_pnl: float
    trades_count: int
    consecutive_losses: int
    last_loss_epoch: float = 0.0
    now_epoch: float = 0.0
    daily_initial_balance: float = 0.0
    daily_realized_pnl: float = 0.0
    daily_opened_trades_count: int = 0
    reconciliation_pending: bool = False
    data_gap_active: bool = False
    stale_quote: bool = False
    state_corrupted: bool = False


@dataclass(frozen=True, slots=True)
class RiskBrakeVerdict:
    """Decisao deterministica de liberacao ou bloqueio de novas compras."""

    allowed: bool
    reason: str


def evaluate_session_risk_brakes(
    config: SessionRiskBrakesConfig,
    snapshot: SessionRiskSnapshot,
) -> RiskBrakeVerdict:
    """Avalia kill-switch, integridade operacional e limites diarios e de sessao."""
    if config.kill_switch_active:
        return RiskBrakeVerdict(allowed=False, reason="kill_switch_manual")
    if config.kill_switch_unavailable:
        return RiskBrakeVerdict(allowed=False, reason="kill_switch_unavailable")
    if snapshot.state_corrupted:
        return RiskBrakeVerdict(allowed=False, reason="risk_state_corrupted")
    if snapshot.reconciliation_pending:
        return RiskBrakeVerdict(allowed=False, reason="reconciliation_pending")
    if snapshot.data_gap_active:
        return RiskBrakeVerdict(allowed=False, reason="data_gap")
    if snapshot.stale_quote:
        return RiskBrakeVerdict(allowed=False, reason="stale_quote")
    if config.max_trades_per_day > 0 and snapshot.daily_opened_trades_count >= config.max_trades_per_day:
        return RiskBrakeVerdict(allowed=False, reason="risk_max_trades_day")
    if config.max_daily_loss_pct > 0.0 and snapshot.daily_initial_balance > 0.0:
        daily_loss_limit = -snapshot.daily_initial_balance * config.max_daily_loss_pct
        if snapshot.daily_realized_pnl <= daily_loss_limit:
            return RiskBrakeVerdict(allowed=False, reason="risk_daily_loss")
    if config.max_trades_per_session > 0 and snapshot.trades_count >= config.max_trades_per_session:
        return RiskBrakeVerdict(allowed=False, reason="risk_max_trades_session")
    if config.stop_loss_pct > 0.0 and snapshot.initial_balance > 0.0:
        loss_limit = -snapshot.initial_balance * config.stop_loss_pct
        if snapshot.realized_pnl <= loss_limit:
            return RiskBrakeVerdict(allowed=False, reason="risk_stop_loss")
    if config.max_drawdown_pct > 0.0 and snapshot.initial_balance > 0.0:
        drawdown = snapshot.peak_pnl - snapshot.realized_pnl
        dd_limit = snapshot.initial_balance * config.max_drawdown_pct
        if drawdown >= dd_limit:
            return RiskBrakeVerdict(allowed=False, reason="risk_max_drawdown")
    if config.max_consecutive_losses > 0 and snapshot.consecutive_losses >= config.max_consecutive_losses:
        elapsed = snapshot.now_epoch - snapshot.last_loss_epoch
        if config.cooldown_seconds <= 0.0 or elapsed < config.cooldown_seconds:
            return RiskBrakeVerdict(allowed=False, reason="risk_consecutive_losses_cooldown")
    return RiskBrakeVerdict(allowed=True, reason="ok")
