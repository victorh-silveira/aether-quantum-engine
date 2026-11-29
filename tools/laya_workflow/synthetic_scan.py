"""Varredura e benchmark Purged Walk-Forward em todos os indices sinteticos da Deriv."""

from __future__ import annotations

import asyncio
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
from websockets.asyncio.client import connect

from src.application.services.orchestrator.ws_bootstrap import resolve_public_ws_url
from tools.laya_workflow.artifacts import write_json
from tools.laya_workflow.tabular_baseline import run_walk_forward_benchmark


async def fetch_active_synthetic_symbols(config: dict) -> list[dict]:
    """Consulta a API publica da Deriv e retorna todos os indices sinteticos ativos."""
    url = resolve_public_ws_url(config)
    async with connect(url, open_timeout=30) as ws:
        await ws.send(json.dumps({"active_symbols": "brief"}))
        resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
    if "error" in resp:
        raise RuntimeError(f"Erro ao listar active_symbols: {resp['error']}")
    synthetics = [s for s in resp.get("active_symbols", []) if s.get("market") == "synthetic_index"]
    return sorted(synthetics, key=lambda x: (str(x.get("submarket", "")), str(x.get("underlying_symbol", ""))))


async def _fetch_candles_page(ws, symbol: str, end_epoch: int, count: int, period: int, req_id: int) -> list[dict]:
    """Busca uma pagina de velas M5 fechadas via WebSocket publico."""
    await ws.send(
        json.dumps(
            {
                "ticks_history": symbol,
                "style": "candles",
                "granularity": period,
                "end": end_epoch,
                "count": count,
                "req_id": req_id,
            }
        )
    )
    resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=45))
    if "error" in resp:
        return []
    return list(resp.get("candles", []))


async def download_symbol_history(
    ws,
    symbol: str,
    out_dir: Path,
    *,
    target_bars: int = 10000,
    period: int = 300,
    force_refresh: bool = False,
) -> int:
    """Baixa historico M5 fechado de um simbolo e grava em candles.parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "candles.parquet"
    history: dict[int, dict] = {}
    if parquet_path.exists() and not force_refresh:
        existing = pl.read_parquet(parquet_path)
        if len(existing) >= max(500, int(target_bars * 0.9)):
            return int(len(existing))
        for row in existing.to_dicts():
            history[int(row["epoch"])] = row
    cursor = min(history) - period if history else (int(time.time()) // period) * period - period
    pages = max(2, math.ceil(target_bars / 1500) + 2)
    for page in range(pages):
        if len(history) >= target_bars:
            break
        batch = await _fetch_candles_page(ws, symbol, cursor + period - 1, 5000, period, page + 1)
        if not batch:
            break
        added = 0
        for row in batch:
            epoch = int(row["epoch"])
            o, h, low, c = (float(row[k]) for k in ("open", "high", "low", "close"))
            if (
                epoch not in history
                and epoch % period == 0
                and all(math.isfinite(v) and v > 0 for v in (o, h, low, c))
                and low <= h
            ):
                history[epoch] = {
                    "symbol": symbol,
                    "granularity": period,
                    "epoch": epoch,
                    "open": o,
                    "high": h,
                    "low": low,
                    "close": c,
                }
                added += 1
        if added == 0:
            break
        cursor = min(history) - period
        await asyncio.sleep(0.25)
    if not history:
        return 0
    ordered = [history[ep] for ep in sorted(history)[-target_bars:]]
    pl.DataFrame(ordered).write_parquet(parquet_path)
    return len(ordered)


def _benchmark_one_symbol(args: tuple[str, Path]) -> tuple[str, dict]:
    """Executa o benchmark Purged Walk-Forward para um simbolo isolado."""
    symbol, sym_dir = args
    try:
        report = run_walk_forward_benchmark(sym_dir)
        return symbol, {"status": "ok", "report": report}
    except Exception as exc:
        return symbol, {"status": "error", "error": str(exc)}


async def supports_rise_fall(ws, symbol: str) -> bool:
    """Verifica via contracts_for se o ativo oferece contratos CALL/PUT reais."""
    await ws.send(json.dumps({"contracts_for": symbol}))
    resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
    if "error" in resp:
        return False
    avail = resp.get("contracts_for", {}).get("available", [])
    return any(c.get("contract_type") in ("CALL", "PUT") and c.get("contract_category") == "callput" for c in avail)


async def _download_all_synthetics(
    cache_root: Path,
    config: dict,
    symbols: list[dict],
    *,
    target_bars: int,
) -> dict[str, int]:
    """Baixa velas M5 dos simbolos sinteticos que realmente oferecem CALL/PUT."""
    url = resolve_public_ws_url(config)
    counts: dict[str, int] = {}
    ws = None
    try:
        for idx, meta in enumerate(symbols, start=1):
            sym = str(meta["underlying_symbol"])
            for attempt in range(3):
                try:
                    if ws is None:
                        ws = await connect(url, open_timeout=30)
                    if not await supports_rise_fall(ws, sym):
                        counts[sym] = 0
                        print(f"SCAN_SKIP [{idx}/{len(symbols)}] {sym}: sem callput em contracts_for", flush=True)
                        break
                    bars = await download_symbol_history(ws, sym, cache_root / sym, target_bars=target_bars)
                    counts[sym] = bars
                    print(f"SCAN_DL [{idx}/{len(symbols)}] {sym}: {bars} barras", flush=True)
                    break
                except Exception as exc:
                    if ws is not None:
                        await ws.close()
                        ws = None
                    if attempt == 2:
                        counts[sym] = 0
                        print(f"SCAN_DL [{idx}/{len(symbols)}] {sym}: FALHA ({exc})", flush=True)
                    await asyncio.sleep(0.5)
    finally:
        if ws is not None:
            await ws.close()
    return counts


def run_synthetic_scan(cache_root: Path, config: dict, *, target_bars: int = 10000) -> dict:
    """Lista todos os sinteticos da Deriv, baixa M5 e executa benchmark Walk-Forward."""
    cache_root.mkdir(parents=True, exist_ok=True)
    symbols = asyncio.run(fetch_active_synthetic_symbols(config))
    counts = asyncio.run(_download_all_synthetics(cache_root, config, symbols, target_bars=target_bars))
    ready = [
        (str(m["underlying_symbol"]), cache_root / str(m["underlying_symbol"]))
        for m in symbols
        if counts.get(str(m["underlying_symbol"]), 0) >= 620
    ]
    bench_results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for sym, res in pool.map(_benchmark_one_symbol, ready):
            bench_results[sym] = res
    rows = []
    go_symbols = []
    for meta in symbols:
        sym = str(meta["underlying_symbol"])
        res = bench_results.get(sym)
        entry: dict = {
            "symbol": sym,
            "name": str(meta.get("underlying_symbol_name", "")),
            "submarket": str(meta.get("submarket", "")),
            "bars": counts.get(sym, 0),
        }
        if res and res["status"] == "ok":
            rep = res["report"]
            best_name, best_oof = max(
                ((k, v["oof"]) for k, v in rep["models"].items()),
                key=lambda item: item[1]["selective_ev_75"],
            )
            entry.update(
                {
                    "kill_switch": rep["kill_switch"],
                    "samples": rep["samples"],
                    "best_model": best_name,
                    "accuracy": best_oof["accuracy"],
                    "selective_coverage": best_oof["selective_coverage"],
                    "selective_accuracy": best_oof["selective_accuracy"],
                    "selective_ev_75": best_oof["selective_ev_75"],
                    "binomial_p_value_75": best_oof["binomial_p_value_75"],
                    "log_loss": best_oof["log_loss"],
                }
            )
            if rep["kill_switch"] == "GO":
                go_symbols.append(sym)
        else:
            entry["kill_switch"] = "SKIP"
            entry["error"] = res["error"] if res else f"barras insuficientes ({counts.get(sym, 0)})"
        rows.append(entry)
    summary = {
        "total_synthetic_symbols": len(symbols),
        "benchmarked": sum(1 for r in rows if r["kill_switch"] in ("GO", "NO-GO")),
        "go_count": len(go_symbols),
        "go_symbols": go_symbols,
        "results": sorted(rows, key=lambda r: float(r.get("selective_ev_75", -9.0)), reverse=True),
    }
    write_json(cache_root / "report.json", summary)
    return summary
