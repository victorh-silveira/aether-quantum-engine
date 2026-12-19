"""Guarda persistente contra reenvio de compra com resultado incerto."""

import json
import logging
import time

from src.application.services.orchestrator.purchase_recovery_audit import recover_study_purchase
from src.application.services.orchestrator.session_persistence_barrier import session_persistence_blocks_trading_cycle
from src.application.services.orchestrator.settlement_helpers import fetch_portfolio, fetch_profit_table
from src.application.services.orchestrator.settlement_queue_ops import get_redis_client


logger = logging.getLogger("AETH")
_DELETE_RESERVED_INTENT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""
_LATE_BROKER_RECORD_GRACE_SECONDS = 30.0


async def pending_purchase_blocks_cycle(orch) -> bool:
    """Reverifica a reserva da conta antes de permitir nova avaliação com compra."""
    if not getattr(orch, "deriv_account_id", ""):
        return getattr(orch, "_laya_intent_check_pending", False) is True
    intent = PurchaseIntent(orch, "", None, "")
    try:
        client = await get_redis_client(orch)
        payload = await client.get(intent.key)
        if not payload:
            orch._laya_intent_check_pending = False
            return False
        orch._laya_intent_check_pending = True
        if not orch.ws.is_running:
            return True
        lock = client.lock(f"{intent.key}:recovery", timeout=90, blocking=False)
        if not await lock.acquire(blocking=False):
            return True
        try:
            payload = await client.get(intent.key)
            orch._laya_intent_check_pending = not await intent.reconcile_pending(client, payload)
            return orch._laya_intent_check_pending
        finally:
            await lock.release()
    except Exception as exc:
        orch._laya_intent_check_pending = True
        logger.warning("RECONCILE: reserva de compra indisponível | erro=%s", type(exc).__name__)
        return True


class PurchaseIntent:
    """Reserva uma compra por conta e conserva o registro em falhas ambiguas."""

    def __init__(
        self, orch, symbol, epoch, direction, *, signal_period_seconds=300, duration_seconds=300, cycle_closed_at=None
    ):
        """Identifica a conta e o sinal associado a compra."""
        self.orch = orch
        self.key = f"aether:deriv:purchase-intent:{orch.deriv_account_id}"
        self.candle_key = self._confirmed_candle_key(symbol, epoch, signal_period_seconds)
        self.data = {"symbol": symbol, "epoch": epoch, "direction": direction}
        if cycle_closed_at is not None:
            self.data.update(
                cycle_closed_at=cycle_closed_at,
                laya_signal_period_seconds=signal_period_seconds,
                laya_contract_duration_seconds=duration_seconds,
            )
        self.client = None
        self.payload = None

    def _confirmed_candle_key(self, symbol, epoch, signal_period_seconds):
        """Identifica a compra confirmada por conta, ativo, período e vela."""
        period = f":{signal_period_seconds}" if signal_period_seconds != 300 else ""
        return f"{self.key}:confirmed:{symbol}{period}:{epoch}"

    async def reserve(self, proposal, stake, *, audit=None):
        """Persiste a intencao antes que o primeiro byte possa sair."""
        self.ensure_ready()
        client = await get_redis_client(self.orch)
        payload = json.dumps(dict(self.data, proposal=proposal, stake=stake, requested_at=time.time(), audit=audit))
        if not await client.set(self.key, payload, nx=True):
            self.orch._laya_intent_check_pending = True
            raise RuntimeError("Compra bloqueada: intencao anterior pendente de reconciliacao")
        self.client = client
        self.payload = payload if audit else None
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
        if row.get("proposal_id"):
            return str(row["proposal_id"]) == str(intent.get("proposal") or "")
        sym = str(intent.get("symbol") or "").upper()
        direction = str(intent.get("direction") or "").upper()
        shortcode = str(row.get("shortcode") or "").upper()
        row_sym = str(row.get("underlying_symbol") or row.get("underlying") or row.get("symbol") or "").upper()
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
        matched = {str(r["contract_id"]): r for r in history if self._matches_intent(r, intent)}
        settled_ids = sorted(matched)
        if intent.get("audit"):
            if len(matched) > 1:
                logger.warning("RECONCILE: compra incerta tem mais de um contrato candidato | cids=%s", settled_ids)
                return False
            if matched:
                if not await recover_study_purchase(self.orch, intent, matched[settled_ids[0]]):
                    return False
            elif time.time() - float(intent["requested_at"]) < (
                int(intent.get("laya_contract_duration_seconds", 300)) + _LATE_BROKER_RECORD_GRACE_SECONDS
            ):
                return False
        if settled_ids and intent.get("symbol") and intent.get("epoch") is not None:
            key = self._confirmed_candle_key(
                intent["symbol"], intent["epoch"], intent.get("laya_signal_period_seconds", 300)
            )
            await client.set(key, "1", ex=900)
        if intent.get("audit"):
            if not await client.eval(_DELETE_RESERVED_INTENT, 1, self.key, payload):
                return False
        else:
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
        if (
            orch.state.active_contracts
            or getattr(orch, "_reconciliation_pending", False)
            or session_persistence_blocks_trading_cycle(orch)
        ):
            raise RuntimeError("Compra bloqueada: liquidacao pendente")

    async def release(self):
        """Libera a reserva depois de recusa explicita ou persistencia do contrato."""
        if self.client is not None:
            if self.payload is None:
                await self.client.delete(self.key)
            else:
                await self.client.eval(_DELETE_RESERVED_INTENT, 1, self.key, self.payload)
            self.client = None
            self.payload = None
