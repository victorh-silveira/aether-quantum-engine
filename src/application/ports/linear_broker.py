"""Porta hexagonal de execucao em corretoras de instrumentos lineares."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.domain.models.laya_decision import LayaDecision
from src.domain.models.linear_order import LinearOrderRequest, LinearPosition, LinearSide, LinearTradeOutcome
from src.domain.models.market_data import Candle


@runtime_checkable
class LayaLinearDecisionPort(Protocol):
    """Contrato assincrono de inferencia Laya System 1 para operacao linear."""

    async def decide(
        self,
        symbol: str,
        candles: list[Candle],
        indicators: dict[str, float],
        settings_context: dict[str, Any],
    ) -> LayaDecision:
        """Executa inferencia simetrica Laya e retorna decisao CALL/PUT."""


@runtime_checkable
class LinearBrokerPort(Protocol):
    """Contrato assincrono para operacao em Forex ECN, Deriv MT5 ou Paper linear."""

    async def get_balance(self) -> float:
        """Retorna saldo disponivel em USD."""

    async def get_tick_quote(self, symbol: str) -> tuple[float, float, float]:
        """Retorna tupla (bid, ask, spread_bps) em tempo real."""

    async def get_order_sizing_specs(
        self, symbol: str, side: LinearSide, entry_price: float, take_profit_price: float
    ) -> tuple[float, float, float, float, float]:
        """Retorna (lucro_por_lote, margem_por_lote, vol_min, vol_step, vol_max)."""

    async def open_position(self, request: LinearOrderRequest) -> LinearPosition:
        """Envia ordem a mercado com take-profit e sem stop loss."""

    async def has_open_position(self, position_id: str) -> bool:
        """Verifica se a posicao ainda esta aberta na corretora."""

    async def close_position(self, position_id: str, exit_price: float, reason: str) -> LinearTradeOutcome:
        """Encerra posicao aberta no preco informado e calcula PnL liquido."""
