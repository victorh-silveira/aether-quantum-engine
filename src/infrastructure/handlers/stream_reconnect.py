"""Reconexao controlada de subscricoes OHLC/tick do StreamHandler."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from src.application.services.orchestrator.engine_mode import training_enabled
from src.application.services.orchestrator.reconnect_cycle_release import release_trading_cycle_after_reconnect
from src.application.services.orchestrator.settlement_backfill import subscribe_open_contract
from src.application.services.orchestrator.ws_bootstrap import (
    open_broker_handshake,
    resolve_public_ws_url,
    subscribe_account_transactions,
    ws_connect_options,
)
from src.application.services.orchestrator.ws_study_account import update_study_account
from src.domain.models.laya_execution import laya_execution_mode


if TYPE_CHECKING:
    from src.infrastructure.handlers.stream_handler import StreamHandler


logger = logging.getLogger("AETH")


def _needs_profit_table_audit(orch: Any) -> bool:
    """True quando ha contratos ou reconciliacao pendente apos queda de rede."""
    state = getattr(orch, "state", None)
    if state is not None and getattr(state, "active_contracts", None) and state.active_contracts:
        return True
    risk = getattr(orch, "risk_manager", None)
    if risk is not None and getattr(risk, "active_contract_ids", None) and risk.active_contract_ids:
        return True
    return bool(getattr(orch, "_reconciliation_pending", False))


def _schedule_profit_audit(orch: Any, *, reason: str) -> None:
    """Delega auditoria profit_table ao TradeHandler quando disponivel."""
    trade_handler = getattr(orch, "trade_handler", None)
    schedule = getattr(trade_handler, "schedule_profit_table_audit", None)
    if callable(schedule):
        schedule(orch, reason=reason)


async def _fetch_fresh_otp_ws_url(orch: Any) -> str:
    """Renova OTP REST de uso unico antes de reabrir o WebSocket."""
    refresh = getattr(orch.auth, "refresh_otp_ws_url", None)
    if callable(refresh):
        return str(await refresh())
    session = await orch.auth.open_trading_session()
    return str(session.ws_url)


async def execute_stream_reconnect(orch: Any, stream: StreamHandler) -> bool:
    """Fecha WS, reabre sessao (publico no treino / OTP na execucao) e reativa mercado."""
    callback = stream.candle_callback
    if callback is None:
        return False
    stream.is_synchronized = False
    opts = ws_connect_options(orch)
    market = vars(orch).get("market_ws", orch.ws)
    try:
        if market.ws:
            await market.close()
        if (
            market is not orch.ws
            or training_enabled(orch)
            or str(getattr(orch, "trading_transport", "ws")).lower() == "rest"
        ):
            await market.connect(resolve_public_ws_url(orch.config), **opts)
        else:
            if laya_execution_mode(orch.config) == "shadow":
                ws_url = await _fetch_fresh_otp_ws_url(orch)
                await orch.ws.connect(ws_url, **opts)
            else:
                session = await open_broker_handshake(orch)
                if str(session.account_id) != orch.deriv_account_id:
                    update_study_account(orch)
                    await orch.ws.close()
                    raise ConnectionError("AUTH: identidade da conta alterada na reconexão")
            orch.ws.subscribe("proposal_open_contract", orch._on_contract_update)
            await subscribe_account_transactions(orch)
            for contract_id in tuple(orch.state.active_contracts):
                await subscribe_open_contract(orch.ws, int(contract_id), timeout=10.0)
        stream.config["_refresh_deriv_history"] = True
        try:
            await stream.start_candle_stream(callback)
        finally:
            stream.config.pop("_refresh_deriv_history", None)
        micro_g = stream.micro_granularity
        if any(len(stream.get_closed_candles(symbol, micro_g)) < 51 for symbol in stream.symbols):
            raise ConnectionError(f"Histórico de {micro_g} s insuficiente após reconexão")
        stream.tick_buffer.reset_live_accumulators()
        stream.tick_buffer.mark_activity()
        loop = asyncio.get_running_loop()
        orch._stream_ready_mono = loop.time()
        release_trading_cycle_after_reconnect(orch)
        logger.debug("WATCHDOG: stream de mercado reconectado")
        if market is orch.ws and _needs_profit_table_audit(orch):
            _schedule_profit_audit(orch, reason="stream_reconnect")
        return True
    except Exception as exc:
        stream.is_synchronized = False
        market.is_running = False
        orch._market_reconnect_error = type(exc).__name__
        logger.debug("WATCHDOG: reconnect_stream falhou (%s)", type(exc).__name__)
        if market is orch.ws:
            _schedule_profit_audit(orch, reason="broker_unavailable")
        return False
