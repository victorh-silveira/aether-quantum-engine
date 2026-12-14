"""Cotacao preliminar e contexto financeiro do ciclo continuo Laya."""

from typing import Any

from src.domain.risk.kelly_recovery import bankroll_base_stake, sizing_from_config


class PreliminaryQuoteUnavailableError(RuntimeError):
    """A Deriv não retornou uma cotação utilizável para o sinal."""


def is_initial_laya_order(orch: Any) -> bool:
    """Identifica a primeira entrada, antes de qualquer liquidação da sessão."""
    return not (getattr(orch, "_session_wins", 0) or getattr(orch, "_session_losses", 0))


async def quote_laya_sizing(orch: Any, decision: Any) -> Any:
    """Consulta payout real sem comprar e calcula stake inicial de referencia."""
    config = orch.config.get("risk_management", {})
    minimum = float(config.get("params", {}).get("stake_min", 1.0))
    base_pct = float(config.get("kelly", {}).get("base_pct", 0.0))
    amount = max(minimum, bankroll_base_stake(float(orch.state.balance), base_pct)) if base_pct > 0 else minimum
    quote = await orch.trade_handler.fetch_proposal_snapshot(
        decision.symbol, decision.direction, amount, {"duration": 5, "duration_unit": "m"}
    )
    if quote is None:
        raise PreliminaryQuoteUnavailableError("LAYA_SIZING cotacao preliminar invalida")
    return sizing_from_config(
        float(orch.state.balance),
        decision.probability,
        float(quote["rate"]),
        float(orch.risk_manager.pending_loss),
        config,
        initial=is_initial_laya_order(orch),
        paroli_step=int(getattr(orch.risk_manager, "paroli_step", 0) or 0),
        paroli_last_stake=float(getattr(orch.risk_manager, "paroli_last_stake", 0.0) or 0.0),
        paroli_last_profit=float(getattr(orch.risk_manager, "paroli_last_profit", 0.0) or 0.0),
    )
