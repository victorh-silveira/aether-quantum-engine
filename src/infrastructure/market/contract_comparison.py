"""Consulta de resultados oficiais restrita às compras observadas na conta demo."""

from typing import Any

import asyncpg

from src.domain.services.contract_report import audit_contracts


_SQL = """
SELECT contract_id, laya_signal_epoch, laya_signal_signature, direction,
       entry_tick_time, entry_tick, exit_tick_time, exit_tick, buy_price, payout, CASE WHEN settlement_source IN ('broker','profit_table')
       AND profit <> 0 AND lower(coalesce(status,'')) NOT IN ('refund','refunded','cancelled','canceled','void')
       AND entry_tick_time >= laya_signal_epoch + 60 AND exit_tick_time > entry_tick_time
       AND entry_tick > 0 AND exit_tick > 0
       AND abs(entry_tick) < 'Infinity'::double precision AND abs(exit_tick) < 'Infinity'::double precision
       AND ((direction='CALL' AND exit_tick>entry_tick) OR (direction='PUT' AND exit_tick<entry_tick))
         = (profit>0) THEN profit>0 END AS win
FROM contract_executions
WHERE contract_id=ANY($1::bigint[]) AND account_mode='demo' AND symbol='R_10'
AND laya_signal_epoch IS NOT NULL AND laya_study_id='demo-live' AND laya_signal_period_seconds=60
AND laya_contract_duration_seconds=60 AND direction IN ('CALL','PUT')
"""


def _official_clock(sample: dict[str, Any], contract: dict[str, Any], ticks: dict[str, list[Any]]) -> dict[str, Any]:
    """Reproduz o movimento no intervalo do contrato sem reescrever a janela virtual."""
    if "entry" not in ticks or "exit" not in ticks or contract["win"] is None:
        return {"win": None, "agreement": None}
    entry, exit_ = ticks["entry"][1], ticks["exit"][1]
    side = sample.get("original") or contract["direction"]
    win = exit_ > entry if side == "CALL" else exit_ < entry
    return {"side": side, "win": win, "agreement": win == contract["win"] if side == contract["direction"] else None}


def _comparison(sample: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    """Compara os extremos e a decisão da referência com a compra confirmada."""
    result: dict[str, Any] = {"contract_id": contract["contract_id"], "epoch": sample["epoch"], "official_ticks": {}}
    for edge in ("entry", "exit"):
        virtual = sample.get(edge)
        official_time = contract.get(f"{edge}_tick_time")
        official_price = contract.get(f"{edge}_tick")
        if official_time is not None and official_price is not None:
            result["official_ticks"][edge] = [official_time, official_price]
        result[edge] = (
            {"seconds": virtual[0] - official_time, "price": round(virtual[1] - official_price, 10)}
            if virtual and official_time is not None and official_price is not None
            else None
        )
    result["official_clock_replay"] = _official_clock(sample, contract, result["official_ticks"])
    aligned_win = result["official_clock_replay"]["win"]
    buy_price, payout = contract.get("buy_price"), contract.get("payout")
    if (
        aligned_win is not None
        and result["official_clock_replay"]["agreement"] is not None
        and buy_price is not None
        and payout is not None
    ):
        result["official_clock_replay"]["pnl_at_official_stake"] = round(
            payout - buy_price if aligned_win else -buy_price, 2
        )

    reference = sample.get("reference")
    result["reference"] = {
        "simulated": reference,
        "official_side": contract["direction"],
        "original_side": sample.get("original"),
        "official_stake": contract.get("buy_price"),
        "demo_sizing": sample.get("demo_sizing"),
        "same_entry": None if reference is None else reference["side"] == contract["direction"],
    }
    return result


async def compare_official(dsn: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Exige ID autorizado, fronteira e assinatura idênticos antes de comparar."""
    indexed = {(int(s["contract_id"]), s["epoch"], s["signature"]): s for s in samples if s.get("contract_id")}
    if not indexed:
        return dict(missing=0, pairs=[], **audit_contracts([]))
    conn = await asyncpg.connect(dsn, timeout=5)
    try:
        records = await conn.fetch(_SQL, [k[0] for k in indexed], timeout=10)
    finally:
        await conn.close()
    rows = []
    pairs = []
    for r in records:
        key = (r["contract_id"], r["laya_signal_epoch"] + 60, r["laya_signal_signature"])
        sample = indexed.get(key, indexed.get((key[0], key[1], None)))
        if sample is None:
            continue
        pairs.append(_comparison(sample, dict(r)))
        sign = 1 if r["direction"] == "CALL" else -1
        rows.append(
            {
                "contract_id": key[0],
                "entry_time": r["entry_tick_time"] or 0,
                "signal_epoch": r["laya_signal_epoch"],
                "side": r["direction"],
                "win": r["win"],
                "simulated_win": None if sample["y"] is None else sample["y"] == sign,
                "study_id": "demo-live",
            }
        )
    return dict(missing=len(indexed) - len(rows), pairs=pairs, **audit_contracts(rows))


def compare_demo_cycles(samples: list[dict[str, Any]], official: dict[str, Any]) -> dict[str, Any]:
    """Compara apenas ciclos com desfecho observado e decisão simulada disponível."""
    pairs = {pair["epoch"]: pair for pair in official.get("pairs", [])}
    cycles = []
    counts: dict[str, int] = {}
    for sample in samples:
        epoch = sample["epoch"]
        demo = sample.get("demo_status")
        reference = sample.get("reference")
        pair = pairs.get(epoch)
        status = "inconclusivo"
        stake_delta = None
        if reference is not None and demo == "skipped":
            status = "divergente" if reference["side"] else "igual"
        if reference is not None and demo == "filled" and pair is not None:
            actual = pair["reference"]
            if actual["official_stake"] is not None:
                stake_delta = round(reference["stake"] - actual["official_stake"], 2)
                status = "igual" if actual["same_entry"] and stake_delta == 0 else "divergente"
        counts[status] = counts.get(status, 0) + 1
        cycles.append(
            {
                "epoch": epoch,
                "demo": demo,
                "demo_reason": sample.get("demo_reason"),
                "reference": reference,
                "status": status,
                "stake_delta": stake_delta,
                "shadow_gap": sample.get("shadow_gap"),
            }
        )
    return {"counts": counts, "cycles": cycles}
