"""Ports de saida (hexagonal) — contratos Protocol sem acoplar infraestrutura."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any, Protocol, runtime_checkable

from src.domain.decision.ev_policy import CalibratedProbabilities
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle


@runtime_checkable
class MarketCandlePort(Protocol):
    """Porta de leitura de velas OHLC para o dominio/aplicacao."""

    async def get_latest_candle(self, symbol: str, granularity: int) -> Candle | None:
        """Retorna a ultima vela fechada do simbolo/timeframe."""

    async def stream_candles(self, symbol: str, granularity: int) -> AsyncIterator[Candle]:
        """Stream assincrono de velas fechadas."""


@runtime_checkable
class SettlementQueuePort(Protocol):
    """Porta da fila de liquidacao (Redis ZSET no adapter)."""

    async def enqueue(self, contract_id: str, _score: float, payload: Mapping[str, Any]) -> bool:
        """Enfileira contrato de forma idempotente; True se novo."""

    async def pop_due(self, _score: float, limit: int = 32) -> list[Mapping[str, Any]]:
        """Remove e retorna contratos vencidos ate score temporal."""


@runtime_checkable
class LayaDecisionPort(Protocol):
    """Porta de decisao binaria continua via motor Laya System 1."""

    async def decide(
        self,
        symbol: str,
        candles: list[Candle],
        indicators: dict[str, float],
        settings_context: dict[str, Any],
    ) -> LayaDecision:
        """Avalia velas, indicadores e configuracoes retornando CALL ou PUT."""


@runtime_checkable
class BrokerPort(Protocol):
    """Porta de cotacao e execucao de contratos na corretora."""

    async def quote_pair(self, symbol: str, stake: float, duration_seconds: int) -> Mapping[str, Any]:
        """Retorna par de cotacoes CALL/PUT para a fronteira corrente."""

    async def buy_contract(self, proposal_id: str, price: float) -> Mapping[str, Any]:
        """Executa compra unica a partir de proposta validada."""


@runtime_checkable
class ClockPort(Protocol):
    """Porta de relogio para isolamento deterministico de tempo em testes e replay."""

    def now_epoch(self) -> float:
        """Retorna timestamp epoch UTC em segundos."""


@runtime_checkable
class DecisionModelPort(Protocol):
    """Porta de modelo probabilistico calibrado congelado."""

    def predict(self, features: Mapping[str, float]) -> CalibratedProbabilities:
        """Produz probabilidades calibradas CALL/PUT/EMPATE."""


@runtime_checkable
class StateStorePort(Protocol):
    """Porta de persistencia efemera de estado de sessao."""

    async def load(self, key: str) -> Mapping[str, Any] | None:
        """Le estado serializado ou None se ausente."""

    async def save(self, key: str, payload: Mapping[str, Any]) -> None:
        """Persiste snapshot de estado de sessao."""


@runtime_checkable
class AuditStorePort(Protocol):
    """Porta de auditoria imutavel de decisoes, intencoes e liquidacoes."""

    async def record_event(self, _event_type: str, payload: Mapping[str, Any]) -> None:
        """Grava evento auditavel com carimbo temporal."""


@runtime_checkable
class TelemetryPort(Protocol):
    """Porta de metricas e observabilidade operacional e de modelo."""

    def record_metric(self, name: str, value: float, labels: Mapping[str, str] | None = None) -> None:
        """Publica metrica numerica rotulada."""


@runtime_checkable
class KillSwitchPort(Protocol):
    """Porta de estado do kill-switch operacional (fail-closed)."""

    async def is_active(self) -> bool:
        """Retorna True quando novas entradas devem ser bloqueadas."""

    async def reason(self) -> str:
        """Retorna motivo estruturado do bloqueio ativo."""
