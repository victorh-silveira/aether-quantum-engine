"""Fallback de liquidacao via profit_table e portfolio quando o poll falha."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
from typing import Any

from src.application.services.orchestrator.engine_supervisor import spawn_background
from src.application.services.orchestrator.settlement_audit import is_transient_broker_error, mark_ws_offline
from src.application.services.orchestrator.settlement_helpers import confirmed_contract_outcome, settlement_seen
from src.application.services.orchestrator.settlement_logic import process_contract_settlement
from src.infrastructure.api.deriv_protocol import query_profit_table


logger = logging.getLogger("AETH")


def _profit_from_row(row: dict) -> float:
    """Extrai lucro liquido de uma linha do profit_table da Deriv."""
    if row.get("profit") is not None:
        return float(row.get("profit") or 0.0)
    sell_p = float(row.get("sell_price") or 0.0)
    buy_p = float(row.get("buy_price") or 0.0)
    if sell_p or buy_p:
        return sell_p - buy_p
    return 0.0


def profit_row_is_complete(row: dict) -> bool:
    """Exige lucro finito ou ambos os preços em uma linha do histórico."""
    if str(row.get("contract_status") or row.get("status") or "").upper() in {"OPEN", "ACTIVE"}:
        return False
    if row.get("profit") is None and (row.get("buy_price") is None or row.get("sell_price") is None):
        return False
    try:
        return math.isfinite(_profit_from_row(row))
    except (TypeError, ValueError):
        return False


def _extract_underlying_from_row(row: dict) -> str | None:
    """Extrai ativo de linha do profit_table, parseando shortcode se necessario."""
    if row.get("symbol"):
        return str(row["symbol"])
    if row.get("underlying"):
        return str(row["underlying"])
    shortcode = row.get("shortcode")
    if isinstance(shortcode, str) and "_" in shortcode:
        parts = shortcode.split("_")
        if len(parts) >= 4 and parts[1] == "R" and parts[2].isdigit():
            return f"{parts[1]}_{parts[2]}"
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return shortcode if isinstance(shortcode, str) else None


def _extract_contract_type_from_row(row: dict) -> str | None:
    """Extrai CALL/PUT da linha de profit_table ou do prefixo do shortcode."""
    raw = str(row.get("contract_type") or "").strip().upper()
    if raw in {"CALL", "PUT"}:
        return raw
    shortcode = row.get("shortcode")
    if isinstance(shortcode, str) and "_" in shortcode:
        prefix = shortcode.split("_", 1)[0].strip().upper()
        if prefix in {"CALL", "PUT"}:
            return prefix
    return None


def settlement_payload_from_profit_row(c_id: int, row: dict) -> dict:
    """Monta payload proposal_open_contract a partir de linha do profit_table."""
    profit = _profit_from_row(row)
    api_status = (row.get("contract_status") or row.get("status") or "").strip()
    if not api_status:
        api_status = "won" if profit > 0 else ("lost" if profit < 0 else "expired")
    return {
        "proposal_open_contract": {
            "contract_id": c_id,
            "audit_source": "profit_table",
            "is_settled": 1,
            "status": api_status,
            "profit": profit,
            "balance_after": row.get("balance_after"),
            "underlying": _extract_underlying_from_row(row),
            "contract_type": _extract_contract_type_from_row(row),
        }
    }


async def subscribe_open_contract(ws: Any, contract_id: int, *, timeout: float) -> None:
    """Inscreve atualizacoes em tempo real para um contrato aberto."""
    await ws.send(
        {
            "proposal_open_contract": 1,
            "contract_id": int(contract_id),
            "subscribe": 1,
        },
        timeout=timeout,
    )


async def fetch_open_contract(ws: Any, contract_id: int, *, timeout: float, subscribe: bool) -> dict | None:
    """Consulta proposal_open_contract e retorna o dict interno ou None."""
    req: dict[str, Any] = {"proposal_open_contract": 1, "contract_id": int(contract_id)}
    if subscribe:
        req["subscribe"] = 1
    res = await ws.send(req, timeout=timeout)
    if "error" in res:
        return None
    poc = res.get("proposal_open_contract")
    return poc if isinstance(poc, dict) else None


async def reconcile_single_contract(orch: Any, contract_id: int) -> bool:
    """Compartilha uma consulta oficial em andamento por contrato."""
    if contract_id in settlement_seen(orch):
        return True
    pending = vars(orch).setdefault("_contract_reconcile_tasks", {})
    task = pending.get(contract_id)
    if task is None:
        task = spawn_background(orch, _query_contract_outcome(orch, contract_id), name=f"reconcile-{contract_id}")
        pending[contract_id] = task

        def finish(done: asyncio.Task) -> None:
            """Limpa o registro e coleta exceções mesmo sem consumidores ativos."""
            pending.pop(contract_id, None)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(finish)
    return await asyncio.shield(task)


async def _query_contract_outcome(orch: Any, contract_id: int) -> bool:
    """Consulta o resultado oficial sem alterar o saldo fora da liquidação."""
    ex = orch.config.get("orchestrator", {}).get("execution", {})
    timeout = float(ex.get("settlement_request_timeout_seconds", 30.0))
    try:
        poc = await fetch_open_contract(orch.ws, contract_id, timeout=timeout, subscribe=False)
    except Exception as exc:
        if is_transient_broker_error(exc):
            mark_ws_offline(orch.ws)
        raise
    if poc and str(poc.get("contract_id")) == str(contract_id) and confirmed_contract_outcome(poc):
        await process_contract_settlement(orch, {"proposal_open_contract": poc})
        return bool(orch.ws.is_running)
    contract = getattr(orch.state, "active_contracts", {}).get(contract_id)
    expiry = getattr(contract, "expiry_time", None)
    if (
        poc
        and str(poc.get("contract_id")) == str(contract_id)
        and str(poc.get("status", "")).upper() in {"OPEN", "ACTIVE"}
        and isinstance(expiry, (int, float))
        and expiry > time.time()
    ):
        return False
    if await backfill_contract_from_profit_table(orch, contract_id):
        return True
    if contract_id in orch.state.active_contracts:
        last = vars(orch).setdefault("_settlement_pending_log_at", {})
        now = time.monotonic()
        if now - last.get(contract_id, -math.inf) >= 60.0:
            last[contract_id] = now
            logger.debug("SETTLE | cid=%s | aguardando confirmação oficial", contract_id)
    return False


async def backfill_contract_from_profit_table(orch: Any, contract_id: int) -> bool:
    """Busca contrato encerrado no profit_table quando proposal_open_contract falha."""
    c_id = int(contract_id)
    limit = int(orch.config.get("orchestrator", {}).get("execution", {}).get("settlement_profit_table_limit", 60))
    try:
        async with asyncio.timeout(30.0):
            for page in range(3):
                rows = await query_profit_table(orch.ws, limit=limit, offset=page * limit, timeout=30.0)
                for row in rows:
                    if str(row.get("contract_id")) == str(c_id) and profit_row_is_complete(row):
                        payload = settlement_payload_from_profit_row(c_id, row)
                        await _enrich_profit_payload_ticks(orch, c_id, payload)
                        await process_contract_settlement(orch, payload)
                        return bool(orch.ws.is_running)
                if len(rows) < limit:
                    break
    except Exception as exc:
        if is_transient_broker_error(exc):
            mark_ws_offline(orch.ws)
        logger.debug("Deriv profit_table indisponível para cid=%s (%s)", c_id, type(exc).__name__)
    return False


async def _enrich_profit_payload_ticks(orch: Any, contract_id: int, payload: dict) -> None:
    """Completa entry_spot, exit_spot e date_expiry via proposal_open_contract."""
    poc_out = payload.get("proposal_open_contract")
    if not isinstance(poc_out, dict):
        return
    try:
        poc = await fetch_open_contract(orch.ws, contract_id, timeout=5.0, subscribe=False)
    except Exception:
        return
    if not isinstance(poc, dict):
        return
    for key in ("entry_spot", "entry_spot_time", "exit_spot", "exit_spot_time", "date_expiry", "date_start"):
        if poc.get(key) is not None and poc_out.get(key) is None:
            poc_out[key] = poc.get(key)


async def backfill_pending_contracts(orch: Any, contract_ids: list[int]) -> int:
    """Tenta liquidar contratos pendentes via profit_table; retorna quantidade processada."""
    settled = 0
    for c_id in list(contract_ids):
        if await reconcile_single_contract(orch, int(c_id)):
            settled += 1
    return settled


async def backfill_unconfirmed_contract_audits(orch: Any, *, limit: int = 60) -> int:
    """Concilia a auditoria historica com o profit_table sem reaplicar P&L a sessao."""
    writer = getattr(orch, "market_writer", None)
    fetch_profits = getattr(writer, "fetch_unconfirmed_contract_profits", None)
    if not callable(fetch_profits):
        return 0
    mode = str(getattr(orch, "config", {}).get("trading", {}).get("mode", "demo"))
    pending = fetch_profits(mode=mode, limit=limit)
    if not inspect.isawaitable(pending):
        return 0
    unconfirmed = await pending
    if not unconfirmed:
        return 0
    try:
        rows = await query_profit_table(orch.ws, limit=limit, timeout=30.0)
    except Exception:
        return 0
    by_id = {int(r["contract_id"]): r for r in rows if isinstance(r, dict) and r.get("contract_id") is not None}
    updated = 0
    from src.application.services.orchestrator.settlement_audit import record_settlement_audit  # noqa: PLC0415

    for c_id, previous_profit in unconfirmed.items():
        row = by_id.get(int(c_id))
        if row is None or not profit_row_is_complete(row):
            continue
        payload = settlement_payload_from_profit_row(int(c_id), row)["proposal_open_contract"]
        if previous_profit is not None and not math.isclose(previous_profit, _profit_from_row(row), abs_tol=0.005):
            logger.warning(
                "SETTLE | cid=%s | P&L inferido=%.2f | P&L oficial=%.2f", c_id, previous_profit, _profit_from_row(row)
            )
        sym = str(payload.get("underlying") or getattr(orch, "anchor", "R_10"))
        contract_stub = type("ContractStub", (), {"direction": str(payload.get("contract_type") or "UNKNOWN")})()
        await record_settlement_audit(orch, payload, contract_stub, sym)
        updated += 1
    return updated
