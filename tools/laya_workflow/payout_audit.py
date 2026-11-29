"""Coletor leve dry-run para auditar payout real em movimento (RB100/RB200)."""

from __future__ import annotations

import asyncio
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from websockets.asyncio.client import connect

from src.application.services.orchestrator.ws_bootstrap import resolve_public_ws_url
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.handlers.trade_handler_proposal_quote import contract_profit_rate
from src.infrastructure.handlers.trade_handler_requests import build_proposal_request
from tools.laya_workflow.artifacts import write_json
from tools.laya_workflow.tabular_baseline import _FEATURE_NAMES, load_tabular_features


def _train_live_models(data_dirs: dict[str, Path]) -> dict[str, HistGradientBoostingClassifier]:
    """Treina classificadores leves nos historicos locais de cada simbolo."""
    models: dict[str, HistGradientBoostingClassifier] = {}
    for sym, sym_dir in data_dirs.items():
        x, y = load_tabular_features(sym_dir)
        clf = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=200,
            learning_rate=0.05,
            max_iter=150,
            l2_regularization=1.0,
            random_state=17,
        )
        clf.fit(x, y)
        models[sym] = clf
    return models


async def _fetch_closed_m5(ws, symbol: str, *, count: int = 125) -> list[Candle]:
    """Busca as ultimas velas M5 fechadas para calcular indicadores causais."""
    end_ep = (int(time.time()) // 300) * 300 - 1
    await ws.send(
        json.dumps(
            {
                "ticks_history": symbol,
                "style": "candles",
                "granularity": 300,
                "end": end_ep,
                "count": count,
            }
        )
    )
    resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
    if "error" in resp:
        raise RuntimeError(f"Historico {symbol}: {resp['error']}")
    candles: list[Candle] = []
    for row in resp.get("candles", []):
        ep = int(row["epoch"])
        if ep % 300 != 0:
            continue
        candles.append(
            Candle(
                symbol,
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                datetime.fromtimestamp(ep, tz=UTC),
                ep,
            )
        )
    return sorted(candles, key=lambda c: c.epoch)[-120:]


async def _quote_direction(ws, symbol: str, direction: TradeDirection, stake: float = 10.0) -> dict:
    """Consulta proposal real M5 na Deriv para uma direcao sem enviar ordem."""
    req = build_proposal_request(symbol, direction, stake, {"duration": 5, "duration_unit": "m"})
    await ws.send(json.dumps(req))
    resp = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
    if "error" in resp:
        return {"enabled": False, "error": resp["error"]}
    prop = resp.get("proposal") or {}
    ask = float(prop.get("ask_price") or 0.0)
    payout = float(prop.get("payout") or 0.0)
    rate = contract_profit_rate(payout, ask)
    return {
        "enabled": rate is not None,
        "ask_price": ask,
        "payout": payout,
        "rate": rate,
    }


async def _collect_sample(ws, symbol: str, model: HistGradientBoostingClassifier) -> dict:
    """Coleta sinal atual, distancia da borda e payouts reais CALL/PUT."""
    candles = await _fetch_closed_m5(ws, symbol)
    if len(candles) < 51:
        raise RuntimeError(f"Velas insuficientes para {symbol}: {len(candles)}")
    snap = compute_indicators(candles).to_dict()
    x_row = np.asarray([[float(snap[name]) for name in _FEATURE_NAMES]], dtype=np.float64)
    p_call = float(model.predict_proba(x_row)[0, 1])
    model_dir = "CALL" if p_call >= 0.5 else "PUT"
    model_conf = max(p_call, 1.0 - p_call)
    q_call = await _quote_direction(ws, symbol, TradeDirection.CALL)
    q_put = await _quote_direction(ws, symbol, TradeDirection.PUT)
    rate_call = q_call.get("rate")
    rate_put = q_put.get("rate")
    rate_dir = rate_call if model_dir == "CALL" else rate_put
    real_edge = (model_conf * (1.0 + float(rate_dir)) - 1.0) if rate_dir is not None else None
    bb_pct = float(snap["bollinger_pct_b"])
    return {
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
        "candle_epoch": int(candles[-1].epoch),
        "symbol": symbol,
        "model_dir": model_dir,
        "p_call": p_call,
        "model_conf": model_conf,
        "bollinger_pct_b": bb_pct,
        "keltner_pct_b": float(snap["keltner_pct_b"]),
        "session_zscore": float(snap["session_zscore"]),
        "rsi_14": float(snap["rsi_14"]),
        "distance_to_edge": abs(bb_pct - 0.5),
        "rate_call": rate_call,
        "rate_put": rate_put,
        "payout_call": q_call.get("payout"),
        "payout_put": q_put.get("payout"),
        "real_edge_dir": real_edge,
    }


def summarize_payout_audit(out_dir: Path, symbols: tuple[str, ...]) -> dict:
    """Consolida distribuicao de payouts reais e comparativo sinal forte vs. neutro."""
    summary: dict[str, dict] = {}
    for sym in symbols:
        path = out_dir / f"{sym}_payout_audit.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        r_call = np.asarray([float(r["rate_call"]) for r in rows if r.get("rate_call") is not None], dtype=np.float64)
        r_put = np.asarray([float(r["rate_put"]) for r in rows if r.get("rate_put") is not None], dtype=np.float64)
        strong = [
            float(r["rate_call"] if r["model_dir"] == "CALL" else r["rate_put"])
            for r in rows
            if float(r["model_conf"]) >= 0.58
            and (r["rate_call"] if r["model_dir"] == "CALL" else r["rate_put"]) is not None
        ]
        neutral = [
            float(r["rate_call"] if r["model_dir"] == "CALL" else r["rate_put"])
            for r in rows
            if float(r["model_conf"]) < 0.58
            and (r["rate_call"] if r["model_dir"] == "CALL" else r["rate_put"]) is not None
        ]
        dists = np.asarray([float(r["distance_to_edge"]) for r in rows], dtype=np.float64)
        r_dir = np.asarray(
            [float(r["rate_call"] if r["model_dir"] == "CALL" else r["rate_put"]) for r in rows],
            dtype=np.float64,
        )
        corr = (
            float(np.corrcoef(dists, r_dir)[0, 1]) if len(rows) > 2 and np.std(dists) > 0 and np.std(r_dir) > 0 else 0.0
        )
        summary[sym] = {
            "n_samples": len(rows),
            "rate_call": {
                "min": float(np.min(r_call)),
                "p10": float(np.percentile(r_call, 10)),
                "median": float(np.median(r_call)),
                "mean": float(np.mean(r_call)),
                "max": float(np.max(r_call)),
            },
            "rate_put": {
                "min": float(np.min(r_put)),
                "p10": float(np.percentile(r_put, 10)),
                "median": float(np.median(r_put)),
                "mean": float(np.mean(r_put)),
                "max": float(np.max(r_put)),
            },
            "strong_signal_n": len(strong),
            "strong_signal_mean_rate": float(np.mean(strong)) if strong else None,
            "neutral_signal_n": len(neutral),
            "neutral_signal_mean_rate": float(np.mean(neutral)) if neutral else None,
            "corr_distance_vs_rate": corr if math.isfinite(corr) else 0.0,
        }
    write_json(out_dir / "summary.json", summary)
    return summary


async def run_payout_audit(
    out_dir: Path,
    config: dict,
    data_dirs: dict[str, Path],
    *,
    interval_seconds: int = 60,
    duration_seconds: int = 14400,
    max_samples: int = 0,
) -> dict:
    """Executa coleta dry-run de proposals reais em movimento e grava resumo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    models = _train_live_models(data_dirs)
    symbols = tuple(data_dirs.keys())
    url = resolve_public_ws_url(config)
    deadline = time.monotonic() + duration_seconds
    sample_idx = 0
    ws = None
    try:
        while time.monotonic() < deadline and (max_samples <= 0 or sample_idx < max_samples):
            sample_idx += 1
            for sym in symbols:
                for attempt in range(3):
                    try:
                        if ws is None:
                            ws = await connect(url, open_timeout=30)
                        row = await _collect_sample(ws, sym, models[sym])
                        jsonl_path = out_dir / f"{sym}_payout_audit.jsonl"
                        with jsonl_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                            fh.flush()
                        print(
                            f"PAYOUT_AUDIT [{sample_idx}] {sym} | dir={row['model_dir']} conf={row['model_conf']:.3f} "
                            f"dist={row['distance_to_edge']:.3f} | rate_C={row['rate_call']:.4f} rate_P={row['rate_put']:.4f}",
                            flush=True,
                        )
                        break
                    except Exception as exc:
                        if ws is not None:
                            await ws.close()
                            ws = None
                        if attempt == 2:
                            print(f"PAYOUT_AUDIT_ERR {sym}: {exc}", flush=True)
                        await asyncio.sleep(1.0)
            if max_samples > 0 and sample_idx >= max_samples:
                break
            await asyncio.sleep(max(1.0, float(interval_seconds)))
    finally:
        if ws is not None:
            await ws.close()
    return summarize_payout_audit(out_dir, symbols)
