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
            reconciled = self.orch.ws.is_running and await self.reconcile_pending(client, await client.get(self.key))
            if not reconciled or not await client.set(self.key, payload, nx=True):
                raise RuntimeError("Compra bloqueada: intencao anterior pendente de reconciliacao")
        self.client = client
        if await client.get(self.candle_key):
            await self.release()
            raise RuntimeError("Compra bloqueada: vela ja executada nesta conta")

    async def confirm(self):
        """Impede uma segunda compra da mesma vela apos liberar a conta."""
        await self.client.set(self.candle_key, "1", ex=900)
        await self.release()

    @staticmethod
    def _matches_intent(row: dict, intent: dict) -> bool:
        """Identifica contrato correspondente por proposal_id ou metadados da compra."""
        if not row.get("contract_id"):
            return False
        if row.get("proposal_id") == intent.get("proposal"):
            return True
        sym = str(intent.get("symbol") or "").upper()
        direction = str(intent.get("direction") or "").upper()
        shortcode = str(row.get("shortcode") or "").upper()
        row_sym = str(row.get("underlying_symbol") or row.get("symbol") or "").upper()
        row_dir = str(row.get("contract_type") or "").upper()
        if not (row_sym == sym or f"_{sym}_" in shortcode):
            return False
        if not (row_dir == direction or shortcode.startswith(f"{direction}_")):
            return False
        p_time = float(row.get("purchase_time") or 0.0)
        b_price = float(row.get("buy_price") or 0.0)
        return (
            abs(p_time - float(intent["requested_at"])) <= 30.0
            and abs(b_price - float(intent.get("stake") or 0.0)) <= 0.05
        )

    async def reconcile_pending(self, client, payload) -> bool:
        """Reconcilia intencao pendente no broker e libera quando liquidada ou ausente."""
        if not payload:
            return True
        intent = json.loads(payload)
        if time.time() - float(intent["requested_at"]) < 15.0:
            return False
        try:
            portfolio = await fetch_portfolio(self.orch.ws, timeout=5)
            history = await fetch_profit_table(self.orch.ws, limit=60, timeout=5)
        except (ConnectionError, TimeoutError, OSError, RuntimeError) as exc:
            logger.warning("RECONCILE: auditoria de compra incerta falhou (%s)", type(exc).__name__)
            return False
        open_ids = sorted(str(r["contract_id"]) for r in portfolio if self._matches_intent(r, intent))
        if open_ids:
            logger.warning("RECONCILE: compra incerta ainda aberta no broker | cids=%s | bloqueio mantido", open_ids)
            return False
        settled_ids = sorted(str(r["contract_id"]) for r in history if self._matches_intent(r, intent))
        if settled_ids and intent.get("symbol") and intent.get("epoch") is not None:
            await client.set(f"{self.key}:confirmed:{intent['symbol']}:{intent['epoch']}", "1", ex=900)
        await client.delete(self.key)
        logger.info(
            "RECONCILE: intencao anterior %s | epoch=%s | cids=%s | bloqueio liberado",
            "liquidada no broker" if settled_ids else "ausente no broker",
            intent.get("epoch"),
            settled_ids,
        )
        return True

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
