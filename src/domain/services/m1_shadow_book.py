"""Carteira retrospectiva M1 isolada por modelo."""

from typing import Any

from src.domain.models.trade import TradeDirection
from src.domain.risk.kelly_recovery import sizing_from_config
from src.domain.risk.risk_manager import RiskManager
from src.domain.services.virtual_loss_gate import (
    VirtualLossState,
    VirtualPendingDecision,
    settle_virtual_decision,
    should_trade_demo,
)


class ShadowBook:
    """Aplica o gate virtual e o dimensionamento do perfil demo sem enviar ordens."""

    def __init__(self, config: dict[str, Any], balance: float) -> None:
        """Inicia saldo, pico e contadores independentes."""
        self._gate = config["laya"]["virtual_loss"]
        self._risk = config["risk_management"]
        self._state = VirtualLossState(period_seconds=60)
        self._last: int | None = None
        self._manager = RiskManager(self._risk)
        self._manager.reset_session(balance)
        self.balance = self._peak = balance
        self.drawdown = 0.0
        self.trades = self.wins = 0

    def _eligible(self, boundary: int, close: float, direction: str, score: float) -> bool:
        """Liquida a previsão anterior pelo fechamento e preserva o gatilho após veto."""
        if not self._gate["enabled"]:
            return True
        if self._last is not None and boundary != self._last + 60:
            self._state = VirtualLossState(period_seconds=60)
        self._last = boundary
        self._state, _ = settle_virtual_decision(self._state, boundary, close, mode=self._gate["mode"], granularity=60)
        if should_trade_demo(self._state.losses, self._gate["threshold"]):
            return score >= float(self._gate["demo_min_probability"])
        pending = VirtualPendingDecision(boundary, TradeDirection[direction], close)
        self._state = VirtualLossState(self._state.losses, pending, 60)
        return False

    def step(
        self, boundary: int, close: float, direction: str, score: float, rate: float, *, won: bool, allowed: bool = True
    ) -> float:
        """Dimensiona antes de consultar o resultado por ticks e devolve o lucro em USD."""
        if not self._eligible(boundary, close, direction, score) or not allowed:
            return 0.0
        if not rate > 0 or rate < self._risk["params"]["min_payout_rate"]:
            return 0.0
        stake: float = sizing_from_config(
            self.balance,
            score,
            rate,
            self._manager.pending_loss,
            self._risk,
            initial=self.trades == 0,
        ).stake
        if not stake:
            return 0.0
        profit = round(stake * rate, 2) if won else -stake
        self.trades += 1
        self.wins += int(won)
        self._manager.on_trade_settled(self.trades, profit)
        self.balance = round(self.balance + profit, 2)
        self._peak = max(self._peak, self.balance)
        self.drawdown = max(self.drawdown, (self._peak - self.balance) / self._peak)
        if self._gate["reset_on_demo_settle"]:
            self._state = VirtualLossState(period_seconds=60)
        return profit
