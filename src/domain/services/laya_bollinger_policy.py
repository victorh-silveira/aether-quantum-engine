"""Regra candidata de consenso Laya e Bollinger para R_10 M5."""

import math
from dataclasses import replace

from src.domain.models.laya_decision import LayaDecision
from src.domain.models.trade import TradeDirection


def bollinger_consensus(
    decision: LayaDecision,
    pct_b: float,
    threshold: float,
    *,
    allow_minority: bool = True,
    veto_lower_inversion: bool = False,
) -> tuple[LayaDecision | None, str]:
    """Retorna o lado com seu escore original ou motivo de SKIP."""
    if not 0 < threshold < 0.5 or not math.isfinite(pct_b):
        return None, "bollinger_invalido"
    if decision.prob_call > decision.prob_put:
        side = TradeDirection.CALL
    elif decision.prob_put > decision.prob_call:
        side = TradeDirection.PUT
    else:
        return decision, "desempate_laya"
    majority = (
        decision
        if decision.direction is side
        else replace(decision, direction=side, probability=max(decision.prob_call, decision.prob_put))
    )
    if threshold < pct_b < 1 - threshold:
        return majority, "maioria_interior"
    confirmed = TradeDirection.CALL if pct_b <= threshold else TradeDirection.PUT
    if majority.direction is confirmed:
        return majority, "maioria_bollinger"
    minority = majority.with_minority_margin(0.20)
    if allow_minority and minority.direction is confirmed:
        if veto_lower_inversion and confirmed is TradeDirection.CALL:
            return None, "minoria_inferior_vetada"
        return minority, "minoria_bollinger"
    return None, "conflito_bollinger"
