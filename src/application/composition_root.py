"""Composition root unico para dependencias de aplicacao (Arquitetura Hexagonal)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.application.ports.outbound import (
    LayaDecisionPort,
    MarketCandlePort,
    SettlementQueuePort,
)


@dataclass(frozen=True, slots=True)
class ApplicationContainer:
    """Agrega adaptadores concretos injetados exclusivamente via portas."""

    market_data: MarketCandlePort
    settlement_queue: SettlementQueuePort
    laya_decision: LayaDecisionPort
    config: dict[str, Any]


def build_application_container(
    *,
    market_data: MarketCandlePort,
    settlement_queue: SettlementQueuePort,
    laya_decision: LayaDecisionPort,
    config: dict[str, Any],
) -> ApplicationContainer:
    """Valida conformidade das portas e retorna container imutavel da sessao."""
    if not isinstance(market_data, MarketCandlePort):
        raise TypeError("market_data deve implementar MarketCandlePort")
    if not isinstance(settlement_queue, SettlementQueuePort):
        raise TypeError("settlement_queue deve implementar SettlementQueuePort")
    if not isinstance(laya_decision, LayaDecisionPort):
        raise TypeError("laya_decision deve implementar LayaDecisionPort")
    return ApplicationContainer(
        market_data=market_data,
        settlement_queue=settlement_queue,
        laya_decision=laya_decision,
        config=dict(config),
    )
