"""Verifica os dois canais Deriv em demo, sem cotar ou comprar contratos."""

import asyncio
import json
import sys
from pathlib import Path

from src.application.services.auth_manager import AuthManager
from src.application.services.orchestrator.ws_bootstrap import resolve_public_ws_url
from src.infrastructure.api.deriv_protocol import parse_balance, query_profit_table, response_rows
from src.infrastructure.api.deriv_rest_client import DerivRestError, select_account
from src.infrastructure.api.websocket_manager import WebSocketManager


async def check() -> None:
    """Consulta velas, reabre a sessao demo e consulta carteira."""
    config = json.loads(Path("config/settings.json").read_text(encoding="utf-8"))
    auth = AuthManager("demo", config)
    market = WebSocketManager(resolve_public_ws_url(config))
    broker = WebSocketManager("")
    try:
        await market.connect(open_timeout=15)
        candles = await market.send(
            {"ticks_history": "R_10", "end": "latest", "count": 55, "style": "candles", "granularity": 300},
            timeout=15,
        )
        if len(candles.get("candles", [])) < 51:
            raise RuntimeError("Historico M5 insuficiente")
        ticks = asyncio.Event()

        async def on_tick(payload):
            """Confirma o recebimento de um tick válido da inscrição."""
            if payload.get("tick", {}).get("symbol") == "R_10":
                ticks.set()

        market.subscribe("tick", on_tick)
        await market.send({"ticks": "R_10", "subscribe": 1}, timeout=15)
        await asyncio.wait_for(ticks.wait(), timeout=15)
        print("Mercado publico: historico M5 recebido")
        print("Broker demo: consultando contas via REST", flush=True)
        account = select_account(await auth.rest_client().list_accounts(), "demo", auth.account_id_override)
        if account.account_type != "demo" or account.status != "active":
            raise RuntimeError("O probe exige uma conta demo ativa")
        for attempt in range(2):
            if attempt:
                await broker.close()
            session = await auth.open_trading_session()
            if session.account_id != account.account_id:
                raise RuntimeError("Conta alterada durante emissao de OTP")
            await broker.connect(session.ws_url, open_timeout=15)
            portfolio = await broker.send({"portfolio": 1}, timeout=15)
            response_rows(portfolio, "portfolio", "contracts")
            parse_balance(await broker.send({"balance": 1}, timeout=15))
            await query_profit_table(broker, limit=1, timeout=15)
        if "ping" not in await market.send({"ping": 1}, timeout=15):
            raise RuntimeError("Mercado publico indisponivel apos reconexao do broker")
        print("Broker demo: carteira consultada em duas sessoes OTP e mercado permaneceu ativo")
        await market.close()
        await market.connect(open_timeout=15)
        if "portfolio" not in await broker.send({"portfolio": 1}, timeout=15):
            raise RuntimeError("Broker autenticado indisponivel apos reconexao de mercado")
        print("Mercado reconectado e sessao autenticada permaneceu ativa")
    finally:
        await asyncio.gather(market.close(), broker.close())


def main() -> int:
    """Executa o diagnóstico e reporta falhas REST sem credenciais ou traceback."""
    try:
        asyncio.run(check())
    except DerivRestError as exc:
        if "HTTP 401" in str(exc):
            print("Deriv REST HTTP 401. Confira o PAT e o App ID usados pelo processo.", file=sys.stderr)
        else:
            print("Falha REST no diagnóstico Deriv.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
