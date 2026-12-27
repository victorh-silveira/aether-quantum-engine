"""Cotacao preliminar e contexto financeiro do ciclo continuo Laya."""

import time
from typing import Any

from src.domain.models.laya_execution import LayaExecutionMode, laya_contract_duration_seconds
from src.domain.risk.kelly_recovery import StakeSizing, bankroll_base_stake
from src.domain.risk.laya_stake import demo_stake_sizing, is_fixed_min_sizing


class PreliminaryQuoteUnavailableError(RuntimeError):
    """A Deriv não retornou uma cotação utilizável para o sinal."""


def is_initial_laya_order(orch: Any) -> bool:
    """Identifica a primeira entrada, antes de qualquer liquidacao da sessao."""
    count = getattr(getattr(orch, "risk_manager", None), "session_trade_count", None)
    if isinstance(count, int):
        return count == 0
    return not (getattr(orch, "_session_wins", 0) or getattr(orch, "_session_losses", 0))


def snapshot_demo_sizing(orch: Any) -> tuple[float, float, bool]:
    """Captura saldo, saldo a recuperar e condição inicial da sessão demo."""
    risk = getattr(orch, "risk_manager", None)
    return float(orch.state.balance), float(getattr(risk, "pending_loss", 0.0) or 0.0), is_initial_laya_order(orch)


async def quote_laya_sizing(
    orch: Any, decision: Any, *, mode: LayaExecutionMode, probability: float | None, formal_study: bool = False
) -> StakeSizing:
    """Consulta payout real sem comprar e calcula stake inicial de referencia."""
    config = orch.config.get("risk_management", {})
    params = config.get("params", {})
    minimum = float(params.get("stake_min", 1.0))
    duration = laya_contract_duration_seconds(orch.config) // 60
    if mode == "shadow" or (mode == "kelly" and probability is None):
        raise PreliminaryQuoteUnavailableError("LAYA_SIZING evidência de compra ausente")
    balance = float(orch.state.balance)
    base_pct = float(config.get("kelly", {}).get("base_pct", 0.0) or 0.0)
    amount = (
        1.0
        if formal_study
        else (minimum if is_fixed_min_sizing(config) else max(minimum, bankroll_base_stake(balance, base_pct)))
    )
    orch._last_quote_requested_at = time.time()
    quote = await orch.trade_handler.fetch_proposal_snapshot(
        decision.symbol, decision.direction, amount, {"duration": duration, "duration_unit": "m"}
    )
    if quote is None:
        raise PreliminaryQuoteUnavailableError("LAYA_SIZING cotacao preliminar invalida")
    orch._last_quote_captured_at = time.time()
    eff_prob = probability if probability is not None else float(getattr(decision, "probability", 0.5))
    pending = float(getattr(getattr(orch, "risk_manager", None), "pending_loss", 0.0) or 0.0)
    return demo_stake_sizing(
        balance,
        float(quote["rate"]),
        config,
        mode,
        eff_prob,
        minimum,
        pending_loss=pending,
        initial=is_initial_laya_order(orch),
        formal_study=formal_study,
    )
