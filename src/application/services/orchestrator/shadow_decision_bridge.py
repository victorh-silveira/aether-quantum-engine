"""Ponte tipada entre observacoes de sombra e o UnifiedShadowEngine por EV conservador."""

from __future__ import annotations

from collections.abc import Mapping

from src.application.services.orchestrator.unified_shadow_engine import (
    ShadowBoundaryEvent,
    UnifiedShadowEngine,
)
from src.domain.decision.ev_policy import CalibratedProbabilities, EvDecision


def evaluate_shadow_observation(
    engine: UnifiedShadowEngine,
    *,
    boundary_epoch: int,
    symbol: str,
    payout_net_call: float,
    payout_net_put: float,
    probabilities_by_policy: Mapping[str, CalibratedProbabilities],
) -> list[tuple[str, int, EvDecision]]:
    """Encaminha uma fronteira observada tipada ao motor unificado de sombra."""
    event = ShadowBoundaryEvent(
        boundary_epoch=int(boundary_epoch),
        symbol=symbol,
        payout_net_call=float(payout_net_call),
        payout_net_put=float(payout_net_put),
        probabilities_by_policy=probabilities_by_policy,
    )
    return engine.evaluate_boundary(event)
