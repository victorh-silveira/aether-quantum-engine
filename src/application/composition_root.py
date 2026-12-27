"""Composition root unico para dependencias de aplicacao (Arquitetura Hexagonal)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.application.ports.outbound import (
    AuditStorePort,
    BrokerPort,
    ClockPort,
    DecisionModelPort,
    KillSwitchPort,
    LayaDecisionPort,
    MarketCandlePort,
    SettlementQueuePort,
    StateStorePort,
    TelemetryPort,
)
from src.domain.models.typed_settings import TypedSettings


class SystemClockAdapter:
    """Adaptador de relogio UTC que implementa ClockPort."""

    def now_epoch(self) -> float:
        """Retorna timestamp epoch UTC corrente em segundos."""
        return time.time()


@dataclass(frozen=True, slots=True)
class ApplicationContainer:
    """Agrega adaptadores concretos injetados exclusivamente via portas."""

    market_data: MarketCandlePort
    settlement_queue: SettlementQueuePort
    laya_decision: LayaDecisionPort
    config: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RuntimeComposition:
    """Container tipado de portas para bootstrap desacoplado do motor."""

    settings: TypedSettings
    clock: ClockPort
    broker: BrokerPort | None = None
    market_data: MarketCandlePort | None = None
    settlement_queue: SettlementQueuePort | None = None
    laya_decision: LayaDecisionPort | None = None
    decision_model: DecisionModelPort | None = None
    state_store: StateStorePort | None = None
    audit_store: AuditStorePort | None = None
    telemetry: TelemetryPort | None = None
    kill_switch: KillSwitchPort | None = None


def compose_runtime_adapters(
    settings: TypedSettings,
    *,
    clock: ClockPort | None = None,
    broker: BrokerPort | None = None,
    market_data: MarketCandlePort | None = None,
    settlement_queue: SettlementQueuePort | None = None,
    laya_decision: LayaDecisionPort | None = None,
    decision_model: DecisionModelPort | None = None,
    state_store: StateStorePort | None = None,
    audit_store: AuditStorePort | None = None,
    telemetry: TelemetryPort | None = None,
    kill_switch: KillSwitchPort | None = None,
) -> RuntimeComposition:
    """Monta adaptadores e portas validando contratos Protocol na raiz de composicao."""
    resolved_clock: ClockPort = clock or SystemClockAdapter()
    if not isinstance(resolved_clock, ClockPort):
        raise TypeError("clock deve implementar ClockPort")
    return RuntimeComposition(
        settings=settings,
        clock=resolved_clock,
        broker=broker,
        market_data=market_data,
        settlement_queue=settlement_queue,
        laya_decision=laya_decision,
        decision_model=decision_model,
        state_store=state_store,
        audit_store=audit_store,
        telemetry=telemetry,
        kill_switch=kill_switch,
    )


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
