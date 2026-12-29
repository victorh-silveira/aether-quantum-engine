"""Adaptador Deriv MT5 para execucao de contratos lineares sem stop loss."""

from __future__ import annotations

import importlib
import time
from typing import Any

from src.domain.models.linear_order import (
    LinearOrderRequest,
    LinearPosition,
    LinearSide,
    LinearTradeOutcome,
    compute_linear_pnl,
)


_DEFAULT_SYMBOL_MAP: dict[str, str] = {
    "frxUSDJPY": "USDJPY",
    "R_10": "Volatility 10 Index",
    "R_25": "Volatility 25 Index",
    "R_50": "Volatility 50 Index",
    "R_75": "Volatility 75 Index",
    "R_100": "Volatility 100 Index",
    "1HZ10V": "Volatility 10 (1s) Index",
    "1HZ25V": "Volatility 25 (1s) Index",
    "1HZ50V": "Volatility 50 (1s) Index",
    "1HZ75V": "Volatility 75 (1s) Index",
    "1HZ100V": "Volatility 100 (1s) Index",
}


class MT5LinearBrokerAdapter:
    """Conecta o motor linear a um terminal MetaTrader 5 (Deriv MT5)."""

    def __init__(self, *, mt5_module: Any | None = None, symbol_map: dict[str, str] | None = None) -> None:
        """Inicializa adaptador MT5 com modulo injetado ou import tardio."""
        self._mt5 = mt5_module
        self._symbol_map = dict(symbol_map or _DEFAULT_SYMBOL_MAP)
        self._positions: dict[str, LinearPosition] = {}

    def _client(self) -> Any:
        """Garante acesso e inicializacao do modulo MetaTrader5."""
        if self._mt5 is None:
            self._mt5 = importlib.import_module("MetaTrader5")
        if not self._mt5.initialize():
            raise RuntimeError("Falha ao inicializar terminal MetaTrader5")
        return self._mt5

    def _mt5_symbol(self, symbol: str) -> str:
        """Converte simbolo Deriv WS para simbolo do terminal MT5."""
        return self._symbol_map.get(symbol, symbol)

    def _filling_mode(self, mt5: Any, mt5_symbol: str) -> int:
        """Seleciona o modo de preenchimento suportado pelo simbolo no servidor MT5."""
        info = mt5.symbol_info(mt5_symbol)
        mode = int(getattr(info, "filling_mode", 0)) if info is not None else 0
        if mode & 1:
            return int(mt5.ORDER_FILLING_FOK)
        if mode & 2:
            return int(mt5.ORDER_FILLING_IOC)
        return int(getattr(mt5, "ORDER_FILLING_RETURN", mt5.ORDER_FILLING_IOC))

    def _normalize_price(self, mt5: Any, mt5_symbol: str, price: float) -> float:
        """Arredonda preco conforme a quantidade de casas decimais do simbolo MT5."""
        info = mt5.symbol_info(mt5_symbol)
        digits = getattr(info, "digits", None) if info is not None else None
        if digits is not None:
            return round(float(price), int(digits))
        return float(price)

    def _normalize_volume(self, mt5: Any, mt5_symbol: str, volume: float) -> float:
        """Ajusta volume para minimo, maximo e passo do simbolo no servidor MT5."""
        info = mt5.symbol_info(mt5_symbol)
        if info is None:
            return float(volume)
        vmin = float(getattr(info, "volume_min", 0.0) or 0.0)
        vstep = float(getattr(info, "volume_step", 0.0) or 0.0)
        vmax = float(getattr(info, "volume_max", 0.0) or 0.0)
        vol = max(vmin, float(volume))
        if vstep > 0.0:
            vol = round(round(vol / vstep) * vstep, 4)
        if vmax > 0.0:
            vol = min(vmax, vol)
        return float(vol)

    def _notional_usd(self, mt5: Any, mt5_symbol: str, volume_lots: float, entry_price: float) -> float:
        """Calcula nocional em USD respeitando contract_size de Forex ou indices."""
        info = mt5.symbol_info(mt5_symbol)
        contract = float(getattr(info, "trade_contract_size", 100000.0) or 100000.0)
        if contract >= 1000.0:
            return float(volume_lots) * contract
        return float(volume_lots) * contract * float(entry_price)

    async def get_balance(self) -> float:
        """Consulta saldo livre da conta MT5."""
        mt5 = self._client()
        info = mt5.account_info()
        if info is None:
            raise RuntimeError("Conta MetaTrader5 indisponivel")
        return float(info.balance)

    async def get_tick_quote(self, symbol: str) -> tuple[float, float, float]:
        """Consulta bid, ask e spread em bps no terminal MT5."""
        mt5 = self._client()
        mt5_symbol = self._mt5_symbol(symbol)
        if hasattr(mt5, "symbol_select"):
            mt5.symbol_select(mt5_symbol)
        tick = mt5.symbol_info_tick(mt5_symbol)
        if tick is None or float(tick.bid) <= 0.0 or float(tick.ask) <= 0.0:
            raise RuntimeError(f"Cotacao MT5 indisponivel para {symbol}")
        bid = float(tick.bid)
        ask = float(tick.ask)
        mid = (bid + ask) / 2.0
        spread_bps = ((ask - bid) / mid) * 10000.0
        return bid, ask, spread_bps

    async def get_order_sizing_specs(
        self, symbol: str, side: LinearSide, entry_price: float, take_profit_price: float
    ) -> tuple[float, float, float, float, float]:
        """Consulta lucro estimado no TP, margem por lote e limites de volume no MT5."""
        mt5 = self._client()
        mt5_symbol = self._mt5_symbol(symbol)
        info = mt5.symbol_info(mt5_symbol)
        order_type = mt5.ORDER_TYPE_BUY if side is LinearSide.LONG else mt5.ORDER_TYPE_SELL
        entry = self._normalize_price(mt5, mt5_symbol, entry_price)
        tp = self._normalize_price(mt5, mt5_symbol, take_profit_price)
        profit_raw = (
            mt5.order_calc_profit(order_type, mt5_symbol, 1.0, entry, tp) if hasattr(mt5, "order_calc_profit") else None
        )
        if profit_raw is None or float(profit_raw) <= 0.0:
            notional = self._notional_usd(mt5, mt5_symbol, 1.0, entry)
            profit_1lot = (abs(tp - entry) / entry) * notional if entry > 0.0 else 0.0
        else:
            profit_1lot = float(profit_raw)
        margin_raw = (
            mt5.order_calc_margin(order_type, mt5_symbol, 1.0, entry) if hasattr(mt5, "order_calc_margin") else None
        )
        margin_1lot = float(margin_raw) if margin_raw is not None and float(margin_raw) > 0.0 else 0.0
        vmin = float(getattr(info, "volume_min", 0.01) or 0.01)
        vstep = float(getattr(info, "volume_step", 0.01) or 0.01)
        vmax = float(getattr(info, "volume_max", 100.0) or 100.0)
        return profit_1lot, margin_1lot, vmin, vstep, vmax

    async def open_position(self, request: LinearOrderRequest) -> LinearPosition:
        """Envia ordem a mercado MT5 com take-profit e sem stop loss."""
        mt5 = self._client()
        term = mt5.terminal_info()
        if term is not None and getattr(term, "trade_allowed", True) is False:
            raise RuntimeError("Algo Trading desabilitado no terminal MetaTrader5")
        mt5_symbol = self._mt5_symbol(request.symbol)
        filling = self._filling_mode(mt5, mt5_symbol)
        entry_price = self._normalize_price(mt5, mt5_symbol, request.entry_price)
        tp_price = self._normalize_price(mt5, mt5_symbol, request.take_profit_price)
        sl_price = (
            self._normalize_price(mt5, mt5_symbol, request.stop_loss_price)
            if request.stop_loss_price is not None and request.stop_loss_price > 0.0
            else None
        )
        volume_lots = self._normalize_volume(mt5, mt5_symbol, request.volume_lots)
        order_type = mt5.ORDER_TYPE_BUY if request.side is LinearSide.LONG else mt5.ORDER_TYPE_SELL
        payload: dict[str, Any] = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": mt5_symbol,
            "volume": volume_lots,
            "type": order_type,
            "price": entry_price,
            "tp": tp_price,
            "deviation": 10,
            "comment": request.model_version[:24],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling,
        }
        if sl_price is not None:
            payload["sl"] = sl_price
        res = mt5.order_send(payload)
        if res is None or int(res.retcode) != int(mt5.TRADE_RETCODE_DONE):
            raise RuntimeError(
                f"Falha ao enviar ordem MT5: retcode={getattr(res, 'retcode', None)} "
                f"comment={getattr(res, 'comment', '')}"
            )
        pos_id = str(getattr(res, "order", None) or getattr(res, "deal", ""))
        pos = LinearPosition(
            position_id=pos_id,
            symbol=request.symbol,
            side=request.side,
            volume_lots=volume_lots,
            entry_price=float(getattr(res, "price", None) or entry_price),
            take_profit_price=tp_price,
            opened_at_epoch=int(time.time()),
            spread_bps=request.spread_bps,
            stop_loss_price=sl_price,
        )
        self._positions[pos_id] = pos
        return pos

    async def has_open_position(self, position_id: str) -> bool:
        """Verifica no terminal MT5 se o ticket ainda possui posicao aberta."""
        mt5 = self._client()
        if position_id.isdigit() and hasattr(mt5, "positions_get"):
            open_pos = mt5.positions_get(ticket=int(position_id))
            return bool(open_pos)
        return position_id in self._positions

    async def close_position(self, position_id: str, exit_price: float, reason: str) -> LinearTradeOutcome:
        """Encerra posicao aberta no MT5 via ordem oposta e retorna resultado."""
        mt5 = self._client()
        pos = self._positions.pop(position_id)
        mt5_symbol = self._mt5_symbol(pos.symbol)
        if position_id.isdigit() and hasattr(mt5, "positions_get"):
            open_pos = mt5.positions_get(ticket=int(position_id))
            if open_pos is not None and len(open_pos) == 0:
                exit_px = pos.take_profit_price
                notional = self._notional_usd(mt5, mt5_symbol, pos.volume_lots, pos.entry_price)
                gross_bps, net_bps, pnl_usd = compute_linear_pnl(
                    pos.side, pos.entry_price, exit_px, notional, pos.spread_bps
                )
                if hasattr(mt5, "history_deals_get"):
                    deals = mt5.history_deals_get(position=int(position_id))
                    if deals:
                        last_deal = deals[-1]
                        exit_px = float(getattr(last_deal, "price", None) or exit_px)
                        gross_bps, net_bps, pnl_usd = compute_linear_pnl(
                            pos.side, pos.entry_price, exit_px, notional, pos.spread_bps
                        )
                        real_pnl = getattr(last_deal, "profit", None)
                        if real_pnl is not None:
                            pnl_usd = float(real_pnl)
                return LinearTradeOutcome(
                    position_id=pos.position_id,
                    symbol=pos.symbol,
                    side=pos.side,
                    entry_price=pos.entry_price,
                    exit_price=exit_px,
                    volume_lots=pos.volume_lots,
                    gross_bps=gross_bps,
                    net_bps=net_bps,
                    pnl_usd=pnl_usd,
                    closed_at_epoch=int(time.time()),
                    exit_reason="tp_or_external_close",
                )
        filling = self._filling_mode(mt5, mt5_symbol)
        norm_exit = self._normalize_price(mt5, mt5_symbol, exit_price)
        norm_vol = self._normalize_volume(mt5, mt5_symbol, pos.volume_lots)
        close_type = mt5.ORDER_TYPE_SELL if pos.side is LinearSide.LONG else mt5.ORDER_TYPE_BUY
        payload = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": mt5_symbol,
            "volume": norm_vol,
            "type": close_type,
            "position": int(position_id) if position_id.isdigit() else 0,
            "price": norm_exit,
            "deviation": 10,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling,
        }
        res = mt5.order_send(payload)
        if res is None or int(res.retcode) != int(mt5.TRADE_RETCODE_DONE):
            raise RuntimeError(
                f"Falha ao encerrar posicao MT5: retcode={getattr(res, 'retcode', None)} "
                f"comment={getattr(res, 'comment', '')}"
            )
        final_price = float(getattr(res, "price", None) or norm_exit)
        notional = self._notional_usd(mt5, mt5_symbol, pos.volume_lots, pos.entry_price)
        gross_bps, net_bps, pnl_usd = compute_linear_pnl(
            pos.side, pos.entry_price, final_price, notional, pos.spread_bps
        )
        return LinearTradeOutcome(
            position_id=pos.position_id,
            symbol=pos.symbol,
            side=pos.side,
            entry_price=pos.entry_price,
            exit_price=final_price,
            volume_lots=pos.volume_lots,
            gross_bps=gross_bps,
            net_bps=net_bps,
            pnl_usd=pnl_usd,
            closed_at_epoch=int(time.time()),
            exit_reason=reason,
        )
