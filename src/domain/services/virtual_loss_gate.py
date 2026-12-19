"""Maquina de estado pura de dominio para gatilho de Loss Virtual."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from src.domain.models.trade import TradeDirection


VirtualLossMode = Literal["consecutive", "accumulated"]


@dataclass(frozen=True, slots=True)
class VirtualPendingDecision:
    """Decisão em sombra aguardando o fechamento da próxima vela do sinal."""

    epoch: int
    direction: TradeDirection
    reference_close: float

    def to_dict(self) -> dict[str, Any]:
        """Serializa a decisao virtual pendente para persistencia."""
        return {
            "epoch": self.epoch,
            "direction": self.direction.name,
            "reference_close": self.reference_close,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> VirtualPendingDecision | None:
        """Reconstroi decisao virtual pendente a partir de dicionario persistido."""
        if not isinstance(payload, dict):
            return None
        raw_dir = str(payload.get("direction") or "")
        if raw_dir not in ("CALL", "PUT"):
            return None
        try:
            epoch = int(payload["epoch"])
            ref_close = float(payload["reference_close"])
        except (KeyError, TypeError, ValueError):
            return None
        return cls(epoch=epoch, direction=TradeDirection[raw_dir], reference_close=ref_close)


@dataclass(frozen=True, slots=True)
class VirtualLossState:
    """Estado imutavel de perdas virtuais acumuladas ou consecutivas."""

    losses: int = 0
    pending: VirtualPendingDecision | None = None
    period_seconds: int = 300

    def to_dict(self) -> dict[str, Any]:
        """Serializa o estado de loss virtual para persistencia."""
        return {
            "losses": self.losses,
            "pending": self.pending.to_dict() if self.pending is not None else None,
            "period_seconds": self.period_seconds,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> VirtualLossState:
        """Reconstroi estado de loss virtual a partir de dicionario persistido."""
        if not isinstance(payload, dict):
            return cls()
        try:
            losses = max(0, int(payload.get("losses", 0) or 0))
        except (TypeError, ValueError):
            losses = 0
        period = payload.get("period_seconds", 300)
        if type(period) is not int or period <= 0:
            return cls()
        return cls(
            losses=losses, pending=VirtualPendingDecision.from_dict(payload.get("pending")), period_seconds=period
        )


def settle_virtual_decision(
    state: VirtualLossState,
    candle_epoch: int,
    candle_close: float,
    *,
    mode: str = "consecutive",
    granularity: int = 300,
) -> tuple[VirtualLossState, str | None]:
    """Liquida decisao sombra pendente pelo fechamento seguinte (empate = LOSS)."""
    pending = state.pending
    if pending is None or candle_epoch < pending.epoch + granularity:
        return state, None
    if candle_epoch > pending.epoch + granularity:
        losses = 0 if mode == "consecutive" else state.losses
        return VirtualLossState(losses=losses, period_seconds=granularity), "GAP"
    won = (
        candle_close > pending.reference_close
        if pending.direction is TradeDirection.CALL
        else candle_close < pending.reference_close
    )
    if won:
        next_losses = 0 if mode == "consecutive" else state.losses
        return VirtualLossState(losses=next_losses, period_seconds=granularity), "WIN"
    return VirtualLossState(losses=state.losses + 1, period_seconds=granularity), "LOSS"


def should_trade_demo(losses: int, threshold: int) -> bool:
    """Indica se o limiar de losses virtuais foi atingido para operar na Demo."""
    return threshold <= 0 or losses >= threshold
