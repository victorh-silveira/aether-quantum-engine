"""Bancada walk-forward purgada em Polars para descoberta de edge real (M1/M5)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import websockets
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.domain.features.feature_vector import FeatureVector
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.market_data import Candle
from src.shared.settings_io import load_settings_json


DEFAULT_VOLATILITY_SYMBOLS = (
    "R_10",
    "R_25",
    "R_50",
    "R_75",
    "R_100",
    "1HZ10V",
    "1HZ25V",
    "1HZ50V",
    "1HZ75V",
    "1HZ100V",
)
DEFAULT_TIMEFRAMES = (60, 300)
PUBLIC_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"


def wilson_ci(wins: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Calcula intervalo de confianca de Wilson (95%) para proporcao de acertos."""
    if total <= 0:
        return 0.0, 0.0
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total) / denom
    return max(0.0, center - half), min(1.0, center + half)


async def fetch_history_and_payout(
    symbols: list[str],
    granularities: list[int],
    count: int = 5000,
    ws_url: str = PUBLIC_WS_URL,
) -> tuple[dict[tuple[str, int], list[Candle]], dict[tuple[str, int], float]]:
    """Coleta ate 5000 velas fechadas e payout real por ativo e timeframe."""
    candles_map: dict[tuple[str, int], list[Candle]] = {}
    payout_map: dict[tuple[str, int], float] = {}
    async with websockets.connect(ws_url, open_timeout=25) as ws:
        for gran in granularities:
            dur_min = max(1, gran // 60)
            for sym in symbols:
                await ws.send(
                    json.dumps(
                        {
                            "ticks_history": sym,
                            "adjust_start_time": 1,
                            "count": int(count),
                            "end": "latest",
                            "granularity": int(gran),
                            "style": "candles",
                        }
                    )
                )
                msg = json.loads(await ws.recv())
                parsed = [
                    Candle(
                        sym,
                        float(c["open"]),
                        float(c["high"]),
                        float(c["low"]),
                        float(c["close"]),
                        datetime.fromtimestamp(int(c["epoch"]), tz=UTC),
                        int(c["epoch"]),
                    )
                    for c in msg.get("candles", [])
                ]
                candles_map[(sym, gran)] = parsed[:-1] if len(parsed) > 1 else []

                await ws.send(
                    json.dumps(
                        {
                            "proposal": 1,
                            "amount": 10,
                            "basis": "stake",
                            "contract_type": "CALL",
                            "currency": "USD",
                            "duration": dur_min,
                            "duration_unit": "m",
                            "underlying_symbol": sym,
                        }
                    )
                )
                pmsg = json.loads(await ws.recv())
                prop = pmsg.get("proposal") or {}
                ask = float(prop.get("ask_price") or 0.0)
                pay = float(prop.get("payout") or 0.0)
                payout_map[(sym, gran)] = ((pay - ask) / ask) if (ask > 0.0 and pay > ask) else 0.7825
    return candles_map, payout_map


def build_feature_table(
    candles: list[Candle],
    cfg: dict[str, Any],
    *,
    window: int = 250,
) -> pl.DataFrame:
    """Extrai tabela Polars causal de FeatureVector e rotulo binario (1=CALL, 0=PUT)."""
    rows: list[dict[str, float | int]] = []
    for idx in range(window, len(candles) - 1):
        win_c = candles[idx - window : idx]
        prev_c = win_c[-1]
        nxt = candles[idx]
        if nxt.close == prev_c.close:
            continue
        snap = compute_indicators(win_c, cfg).to_dict()
        fv = FeatureVector.from_canonical_or_legacy(snap, strict_canonical=True, strict_legacy=False)
        row = dict(fv.to_canonical_dict())
        row["epoch"] = int(prev_c.epoch)
        row["prev_up"] = 1.0 if prev_c.close >= prev_c.open else 0.0
        row["target_call"] = 1 if nxt.close > prev_c.close else 0
        rows.append(row)
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def _summarize_oos(
    symbol: str,
    tf_label: str,
    model_name: str,
    wins: int,
    total: int,
    payout_rate: float,
) -> dict[str, Any]:
    """Calcula WR, IC95% Wilson, breakeven e EV fora da amostra."""
    be = 1.0 / (1.0 + payout_rate)
    lo, hi = wilson_ci(wins, total)
    wr = (wins / total) if total > 0 else 0.0
    ev = (wr * (1.0 + payout_rate) - 1.0) if total > 0 else 0.0
    approved = total >= 30 and lo > be
    return {
        "symbol": symbol,
        "tf": tf_label,
        "model": model_name,
        "payout_pct": payout_rate * 100.0,
        "be_pct": be * 100.0,
        "oos_n": total,
        "wins": wins,
        "wr_pct": wr * 100.0,
        "ci_low_pct": lo * 100.0,
        "ci_high_pct": hi * 100.0,
        "ev_pct": ev * 100.0,
        "approved": approved,
    }


def evaluate_walk_forward(
    symbol: str,
    granularity: int,
    df: pl.DataFrame,
    payout_rate: float,
    *,
    purge: int = 50,
    ev_margin: float = 0.02,
) -> list[dict[str, Any]]:
    """Executa split purgado (60% treino -> purga -> 20% validacao -> purga -> 20% OOS)."""
    tf_label = f"M{granularity // 60}"
    n_rows = df.height
    if n_rows < 300:
        return [_summarize_oos(symbol, tf_label, "SemDados", 0, 0, payout_rate)]
    train_end = int(n_rows * 0.60)
    cal_start = train_end + purge
    cal_end = int(n_rows * 0.80)
    test_start = cal_end + purge
    if cal_start >= cal_end or test_start >= n_rows - 20:
        return [_summarize_oos(symbol, tf_label, "SemDados", 0, 0, payout_rate)]

    feature_cols = [c for c in df.columns if c not in {"epoch", "target_call", "prev_up"}]
    x_all = df.select(feature_cols).to_numpy().astype(np.float64)
    y_all = df["target_call"].to_numpy().astype(np.int64)
    prev_up = df["prev_up"].to_numpy().astype(np.int64)

    x_train, y_train = x_all[:train_end], y_all[:train_end]
    x_test, y_test = x_all[test_start:], y_all[test_start:]
    prev_test = prev_up[test_start:]
    be = 1.0 / (1.0 + payout_rate)
    thr = min(0.95, be + ev_margin)

    results: list[dict[str, Any]] = []
    mom_wins = int(np.sum(prev_test == y_test))
    rev_wins = int(np.sum((1 - prev_test) == y_test))
    results.append(_summarize_oos(symbol, tf_label, "Continuacao", mom_wins, len(y_test), payout_rate))
    results.append(_summarize_oos(symbol, tf_label, "Reversao", rev_wins, len(y_test), payout_rate))

    models = [
        ("LogL2", make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=1000))),
        ("GBM", HistGradientBoostingClassifier(max_depth=3, max_iter=80, min_samples_leaf=30, random_state=42)),
    ]
    for mname, clf in models:
        clf.fit(x_train, y_train)
        probs = clf.predict_proba(x_test)[:, 1]
        pick_call = probs >= thr
        pick_put = (1.0 - probs) >= thr
        mask = pick_call | pick_put
        pred = np.where(pick_call, 1, 0)
        selected_n = int(np.sum(mask))
        selected_w = int(np.sum(pred[mask] == y_test[mask])) if selected_n > 0 else 0
        results.append(_summarize_oos(symbol, tf_label, mname, selected_w, selected_n, payout_rate))
    return results


def format_scan_table(rows: list[dict[str, Any]]) -> str:
    """Formata a tabela OOS ordenada por EV/trade decrescente sem emojis."""
    header = (
        f"{'Ativo':<10} | {'TF':<3} | {'Modelo':<11} | {'Pay%':>5} | {'BE%':>5} | "
        f"{'OOS N':>5} | {'WR%':>6} | {'IC95%':>15} | {'EV/tr':>7} | {'Status':<9}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    ordered = sorted(
        rows,
        key=lambda r: (int(r["approved"]), int(r["oos_n"] >= 30), float(r["ev_pct"]), float(r["ci_low_pct"])),
        reverse=True,
    )
    for r in ordered:
        ci_txt = f"[{r['ci_low_pct']:4.1f}%, {r['ci_high_pct']:4.1f}%]"
        st = "APROVADO" if r["approved"] else "REPROVADO"
        lines.append(
            f"{r['symbol']:<10} | {r['tf']:<3} | {r['model']:<11} | {r['payout_pct']:4.1f}% | "
            f"{r['be_pct']:4.1f}% | {r['oos_n']:5d} | {r['wr_pct']:5.2f}% | {ci_txt:>15} | "
            f"{r['ev_pct']:+6.2f}% | {st:<9}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Executa varredura walk-forward em ativos sinteticos e reais (M1 e M5)."""
    parser = argparse.ArgumentParser(description="Edge scanner walk-forward purgado em ativos Deriv.")
    parser.add_argument("--settings", default="config/settings.json")
    parser.add_argument("--symbols", default=",".join(DEFAULT_VOLATILITY_SYMBOLS))
    parser.add_argument("--timeframes", default="60,300")
    parser.add_argument("--candles", type=int, default=5000)
    args = parser.parse_args(argv)

    cfg = (
        load_settings_json()
        if args.settings == "config/settings.json"
        else json.loads(Path(args.settings).read_text(encoding="utf-8"))
    )
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    grans = [int(g.strip()) for g in args.timeframes.split(",") if g.strip()]
    ws_url = str(cfg.get("api_config", {}).get("public_ws_url", PUBLIC_WS_URL))
    candles_map, payout_map = asyncio.run(fetch_history_and_payout(symbols, grans, count=args.candles, ws_url=ws_url))

    all_rows: list[dict[str, Any]] = []
    for gran in grans:
        for sym in symbols:
            candles = candles_map.get((sym, gran), [])
            df = build_feature_table(candles, cfg)
            all_rows.extend(evaluate_walk_forward(sym, gran, df, payout_map.get((sym, gran), 0.7825)))
    sys.stdout.write(format_scan_table(all_rows) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
