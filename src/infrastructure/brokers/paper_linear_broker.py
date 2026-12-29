"""Adaptador Paper em memoria para execucao linear deterministica."""

from __future__ import annotations

import time

from src.domain.models.linear_order import (
    LinearOrderRequest,
    LinearPosition,
    LinearSide,
    LinearTradeOutcome,
    compute_linear_pnl,
)


class PaperLinearBrokerAdapter:
    """Simula corretora Forex ECN / Deriv MT5 com spread real em bps."""

    def __init__(
        self,
        *,
        initial_balance: float = 10000.0,
        default_price: float = 150.0,
        spread_bps: float = 0.5,
    ) -> None:
        """Inicializa saldo virtual, cotacao atual e spread em bps."""
        self.balance = float(initial_balance)
        self.prices: dict[str, float] = {}
        self.default_price = float(default_price)
        self.spread_bps = float(spread_bps)
        self.positions: dict[str, LinearPosition] = {}
        self._seq = 0

    def set_mid_price(self, symbol: str, mid_price: float) -> None:
        """Atualiza o preco medio corrente do ativo para cotacao bid/ask."""
        self.prices[symbol] = float(mid_price)

    async def get_balance(self) -> float:
        """Retorna saldo disponivel em USD."""
        return self.balance

    async def get_tick_quote(self, symbol: str) -> tuple[float, float, float]:
        """Retorna (bid, ask, spread_bps) com base no preco medio e spread configurado."""
        mid = self.prices.get(symbol, self.default_price)
        half = mid * (self.spread_bps / 20000.0)
        return mid - half, mid + half, self.spread_bps

    async def get_order_sizing_specs(
        self, symbol: str, side: LinearSide, entry_price: float, take_profit_price: float
    ) -> tuple[float, float, float, float, float]:
        """Retorna especificacoes simuladas de lucro e margem por lote."""
        _ = (symbol, side)
        profit_per_lot = (abs(take_profit_price - entry_price) / entry_price) * 100000.0 if entry_price > 0.0 else 0.0
        return profit_per_lot, 100.0, 0.01, 0.01, 100.0

    async def open_position(self, request: LinearOrderRequest) -> LinearPosition:
        """Registra abertura de posicao linear sem stop loss."""
        self._seq += 1
        pos_id = f"paper-{self._seq}"
        pos = LinearPosition(
            position_id=pos_id,
            symbol=request.symbol,
            side=request.side,
            volume_lots=request.volume_lots,
            entry_price=request.entry_price,
            take_profit_price=request.take_profit_price,
            opened_at_epoch=int(time.time()),
            spread_bps=request.spread_bps,
            stop_loss_price=request.stop_loss_price,
        )
        self.positions[pos_id] = pos
        return pos

    async def has_open_position(self, position_id: str) -> bool:
        """Verifica se a posicao simulada ainda esta aberta."""
        return position_id in self.positions

    async def close_position(self, position_id: str, exit_price: float, reason: str) -> LinearTradeOutcome:
        """Liquida a posicao aberta e atualiza o saldo com o PnL liquido."""
        pos = self.positions.pop(position_id)
        notional = pos.volume_lots * 100000.0
        gross_bps, net_bps, pnl_usd = compute_linear_pnl(
            pos.side, pos.entry_price, exit_price, notional, pos.spread_bps
        )
        self.balance = round(self.balance + pnl_usd, 2)
        return LinearTradeOutcome(
            position_id=pos.position_id,
            symbol=pos.symbol,
            side=pos.side,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            volume_lots=pos.volume_lots,
            gross_bps=gross_bps,
            net_bps=net_bps,
            pnl_usd=pnl_usd,
            closed_at_epoch=int(time.time()),
            exit_reason=reason,
        )
