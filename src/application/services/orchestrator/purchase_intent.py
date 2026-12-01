"""Guarda persistente contra reenvio de compra com resultado incerto."""

import json
import logging
import time

from src.application.services.orchestrator.settlement_helpers import fetch_portfolio, fetch_profit_table
from src.application.services.orchestrator.settlement_queue_ops import get_redis_client


logger = logging.getLogger("AETH")


class PurchaseIntent:
    """Reserva uma compra por conta e conserva o registro em falhas ambiguas."""

    def __init__(self, orch, symbol, epoch, direction):
        """Identifica a conta e o sinal associado a compra."""
        self.orch = orch
        self.key = f"aether:deriv:purchase-intent:{orch.deriv_account_id}"
        self.candle_key = f"{self.key}:confirmed:{symbol}:{epoch}"
        self.data = {"symbol": symbol, "epoch": epoch, "direction": direction}
        self.client = None

    async def reserve(self, proposal, stake):
        """Persiste a intencao antes que o primeiro byte possa sair."""
        self.ensure_ready()
        client = await get_redis_client(self.orch)
        payload = json.dumps(dict(self.data, proposal=proposal, stake=stake, requested_at=time.time()))
        if not await client.set(self.key, payload, nx=True):
            if self.orch.ws.is_running:
                await self.audit_unconfirmed(await client.get(self.key))
            raise RuntimeError("Compra bloqueada: intencao anterior pendente de reconciliacao")
        self.client = client
        if await client.get(self.candle_key):
            await self.release()
            raise RuntimeError("Compra bloqueada: vela ja executada nesta conta")

    async def confirm(self):
        """Impede uma segunda compra da mesma vela apos liberar a conta."""
        await self.client.set(self.candle_key, "1", ex=900)
        await self.release()

    async def audit_unconfirmed(self, payload):
        """Consulta evidencias da compra apos a quarentena e conserva o bloqueio."""
        if not payload:
            return
        intent = json.loads(payload)
        if time.time() - float(intent["requested_at"]) < 900:
            return
        try:
            portfolio = await fetch_portfolio(self.orch.ws, timeout=5)
            history = await fetch_profit_table(self.orch.ws, limit=60, timeout=5)
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as exc:
            logger.warning("RECONCILE: auditoria de compra incerta falhou (%s)", type(exc).__name__)
            return
        matches = {
            row["contract_id"]
            for row in (*portfolio, *history)
            if row.get("proposal_id") == intent["proposal"] and row.get("contract_id")
        }
        logger.warning(
            "RECONCILE: compra incerta | epoch=%s | contratos por proposal_id=%s | bloqueio mantido",
            intent["epoch"],
            sorted(map(str, matches)),
        )

    def ensure_ready(self):
        """Verifica os dois canais, a sincronia do mercado e contratos ativos."""
        orch = self.orch
        if not orch.ws.is_running or not orch.market_ws.is_running or not orch.stream.is_synchronized:
            raise RuntimeError("Compra bloqueada: canais Deriv indisponiveis")
        if orch.state.active_contracts or getattr(orch, "_reconciliation_pending", False):
            raise RuntimeError("Compra bloqueada: liquidacao pendente")

    async def release(self):
        """Libera a reserva depois de recusa explicita ou persistencia do contrato."""
        if self.client is not None:
            await self.client.delete(self.key)
            self.client = None
