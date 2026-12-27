"""Freios puros de integridade operacional e kill-switch."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class SessionRiskBrakesConfig:
    """Limites imutaveis de protecao operacional contra falhas de dados e kill-switch."""

    max_quote_age_decision_seconds: float = 2.0
    max_quote_age_send_seconds: float = 3.0
    max_tick_age_seconds: float = 2.0
    max_future_clock_skew_seconds: float = 1.0
    required_candles: int = 250
    kill_switch_active: bool = False
    kill_switch_unavailable: bool = False

    def __post_init__(self) -> None:
        """Valida faixas seguras dos freios operacionais."""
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
    """Estado operacional instantaneo usado pelos guardas de integridade."""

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
    """Avalia kill-switch e integridade operacional de dados, cotacao e estado."""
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
    return RiskBrakeVerdict(allowed=True, reason="ok")
