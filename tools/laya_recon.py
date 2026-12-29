"""Reconhecimento multi-indices com payout real, EV e simetria de polaridade."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import websockets

from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.market_data import Candle
from src.domain.services.candle_mirror import combine_polarity_probs, mirror_candles
from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter
from src.shared.settings_io import load_settings_json
from tools.edge_scanner import build_feature_table, evaluate_walk_forward, format_scan_table


DEFAULT_SYMBOLS = ("R_10", "R_25", "R_50", "R_75", "R_100", "1HZ10V", "1HZ25V", "1HZ50V", "1HZ75V", "1HZ100V")
PUBLIC_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"


async def fetch_closed_candles_and_payouts(
    symbols: list[str],
    count: int = 355,
    ws_url: str = PUBLIC_WS_URL,
    *,
    fallback_breakeven: float = 0.561,
) -> tuple[dict[str, list[Candle]], dict[str, float]]:
    """Coleta velas M1 fechadas e payout real via WSS publico da Deriv."""
    candles_map: dict[str, list[Candle]] = {}
    payout_map: dict[str, float] = {}
    default_payout = (1.0 / fallback_breakeven) - 1.0 if 0.0 < fallback_breakeven < 1.0 else 0.7825
    async with websockets.connect(ws_url, open_timeout=20) as ws:
        for sym in symbols:
            payload = {
                "ticks_history": sym,
                "adjust_start_time": 1,
                "count": int(count),
                "end": "latest",
                "granularity": 60,
                "style": "candles",
            }
            await ws.send(json.dumps(payload))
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
            candles_map[sym] = parsed[:-1] if len(parsed) > 1 else []
            await ws.send(
                json.dumps(
                    {
                        "proposal": 1,
                        "amount": 10,
                        "basis": "stake",
                        "contract_type": "CALL",
                        "currency": "USD",
                        "duration": 1,
                        "duration_unit": "m",
                        "underlying_symbol": sym,
                    }
                )
            )
            pmsg = json.loads(await ws.recv())
            prop = pmsg.get("proposal") or {}
            ask = float(prop.get("ask_price") or 0.0)
            pay = float(prop.get("payout") or 0.0)
            payout_map[sym] = ((pay - ask) / ask) if (ask > 0.0 and pay > ask) else default_payout
    return candles_map, payout_map


async def fetch_recon_bundle(
    symbols: list[str],
    count: int = 355,
    ws_url: str = PUBLIC_WS_URL,
    *,
    fallback_breakeven: float = 0.561,
) -> tuple[dict[str, list[Candle]], dict[str, float]]:
    """Coleta velas fechadas e payouts RISE/FALL nos indices de volatilidade."""
    return await fetch_closed_candles_and_payouts(
        symbols, count=count, ws_url=ws_url, fallback_breakeven=fallback_breakeven
    )


async def fetch_closed_candles(
    symbols: list[str], count: int = 355, ws_url: str = PUBLIC_WS_URL
) -> dict[str, list[Candle]]:
    """Mantem compatibilidade para coleta apenas de velas fechadas."""
    candles_map, _ = await fetch_closed_candles_and_payouts(symbols, count=count, ws_url=ws_url)
    return candles_map


def evaluate_symbol_candles(
    symbol: str,
    candles: list[Candle],
    adapter: Any,
    cfg: dict[str, Any],
    *,
    breakeven: float = 0.561,
    payout_rate: float | None = None,
    window: int = 250,
) -> dict[str, Any]:
    """Avalia vies original, simetria de polaridade, breakeven e EV real por entrada."""
    eff_payout = float(payout_rate) if payout_rate is not None and payout_rate > 0.0 else (1.0 / breakeven - 1.0)
    eff_be = 1.0 / (1.0 + eff_payout)
    if len(candles) < window + 2:
        return {
            "symbol": symbol,
            "samples": 0,
            "bias_pp": 0.0,
            "orig_call_pct": 0.0,
            "orig_wr_pct": 0.0,
            "sym_call_pct": 0.0,
            "sym_wr_pct": 0.0,
            "sym_be_n": 0,
            "sym_be_wr_pct": 0.0,
            "be_pct": eff_be * 100.0,
            "ev_pct": 0.0,
        }
    cfg_orig = {**cfg, "laya": {**cfg.get("laya", {}), "polarity_symmetric": False}}
    orig_calls: list[float] = []
    mirr_calls: list[float] = []
    orig_w = sym_w = orig_c = sym_c = n = be_n = be_w = 0
    for idx in range(window, len(candles) - 1):
        win_c = candles[idx - window : idx]
        nxt = candles[idx]
        if nxt.close == win_c[-1].close:
            continue
        actual = "CALL" if nxt.close > win_c[-1].close else "PUT"
        ind = compute_indicators(win_c, cfg_orig).to_dict()
        d_orig = adapter._predict_sync(symbol, win_c, ind, cfg_orig)
        m_c = mirror_candles(win_c)
        ind_m = compute_indicators(m_c, cfg_orig).to_dict()
        d_mirr = adapter._predict_sync(symbol, m_c, ind_m, cfg_orig)
        s_dir, p_call_sym, p_put_sym, _ = combine_polarity_probs(
            d_orig.prob_call,
            d_orig.prob_put,
            d_orig.confidence,
            d_mirr.prob_call,
            d_mirr.prob_put,
            d_mirr.confidence,
            ema_mid=float(ind.get("ema_15", 0.0)),
            ema_slow=float(ind.get("ema_50", 0.0)),
        )
        orig_calls.append(d_orig.prob_call)
        mirr_calls.append(d_mirr.prob_call)
        n += 1
        odir = "CALL" if d_orig.prob_call >= d_orig.prob_put else "PUT"
        orig_c += int(odir == "CALL")
        sym_c += int(s_dir.value == "CALL")
        orig_w += int(odir == actual)
        sym_w += int(s_dir.value == actual)
        if max(p_call_sym, p_put_sym) > eff_be:
            be_n += 1
            be_w += int(s_dir.value == actual)
    if n == 0:
        return evaluate_symbol_candles(
            symbol, [], adapter, cfg, breakeven=breakeven, payout_rate=payout_rate, window=window
        )
    bias_pp = (sum((a + b) / 2.0 - 0.5 for a, b in zip(orig_calls, mirr_calls, strict=True)) / n) * 100.0
    be_wr = (be_w / be_n) if be_n else 0.0
    ev_pct = ((be_wr * (1.0 + eff_payout) - 1.0) * 100.0) if be_n else 0.0
    return {
        "symbol": symbol,
        "samples": n,
        "bias_pp": bias_pp,
        "orig_call_pct": orig_c / n * 100.0,
        "orig_wr_pct": orig_w / n * 100.0,
        "sym_call_pct": sym_c / n * 100.0,
        "sym_wr_pct": sym_w / n * 100.0,
        "sym_be_n": be_n,
        "sym_be_wr_pct": be_wr * 100.0,
        "be_pct": eff_be * 100.0,
        "ev_pct": ev_pct,
    }


def _asset_rank_key(row: dict[str, Any], *, min_entries: int = 5) -> tuple[int, int, float, int, float]:
    """Chave de ordenacao decrescente por EV, volume minimo, Sym>BE WR% e Sym WR%."""
    samples = int(row.get("samples", 0))
    be_n = int(row.get("sym_be_n", 0))
    return (
        int(samples > 0 and be_n >= min_entries),
        int(samples > 0),
        float(row.get("ev_pct", row.get("sym_be_wr_pct", 0.0))),
        be_n,
        float(row.get("sym_wr_pct", 0.0)),
    )


def select_best_asset(rows: list[dict[str, Any]], *, min_entries: int = 5) -> dict[str, Any] | None:
    """Seleciona o ativo com maior EV real acima do breakeven e volume minimo."""
    pool = [r for r in rows if int(r.get("samples", 0)) > 0]
    if not pool:
        return None
    return max(pool, key=lambda r: _asset_rank_key(r, min_entries=min_entries))


def format_recon_table(rows: list[dict[str, Any]]) -> str:
    """Formata a tabela comparativa multi-indices em ordem decrescente sem emojis."""
    header = (
        f"{'Ativo':<8} | {'BE%':>5} | {'Vies Orig (pp)':>14} | {'Orig CALL%':>10} | {'Orig WR%':>8} | "
        f"{'Sym CALL%':>9} | {'Sym WR%':>7} | {'Sym > BE (N)':>12} | {'Sym > BE WR%':>12} | {'EV/tr':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for row in sorted(rows, key=_asset_rank_key, reverse=True):
        be_pct = float(row.get("be_pct", 56.1))
        ev_pct = float(row.get("ev_pct", 0.0))
        lines.append(
            f"{row['symbol']:<8} | {be_pct:4.1f}% | {row['bias_pp']:+14.2f} | {row['orig_call_pct']:9.1f}% | "
            f"{row['orig_wr_pct']:7.2f}% | {row['sym_call_pct']:8.1f}% | {row['sym_wr_pct']:6.2f}% | "
            f"{row['sym_be_n']:12d} | {row['sym_be_wr_pct']:11.2f}% | {ev_pct:+6.2f}%"
        )
    best = select_best_asset(rows)
    if best is not None:
        lines.append(sep)
        lines.append(
            f"RECON_MELHOR_ATIVO | symbol={best['symbol']} | ev={float(best.get('ev_pct', 0.0)):+.2f}% "
            f"| sym_be_wr={best['sym_be_wr_pct']:.2f}% | sym_be_n={best['sym_be_n']} | sym_wr={best['sym_wr_pct']:.2f}%"
        )
    return "\n".join(lines)


def apply_best_asset(settings_path: Path, symbol: str) -> None:
    """Atualiza anchor e symbols no arquivo de configuracao com o melhor ativo."""
    payload = json.loads(settings_path.read_text(encoding="utf-8"))
    payload["anchor"] = symbol
    payload["symbols"] = [symbol]
    settings_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Executa o reconhecimento multi-indices na GPU/CPU e imprime a tabela final."""
    parser = argparse.ArgumentParser(description="Reconhecimento Laya em indices sinteticos e ativos reais.")
    parser.add_argument("--settings", default="config/settings.json")
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--candles", type=int, default=355)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--breakeven", type=float, default=0.561)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)

    settings_file = Path(args.settings)
    cfg = (
        load_settings_json()
        if args.settings == "config/settings.json"
        else json.loads(settings_file.read_text(encoding="utf-8"))
    )
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    laya_cfg = cfg.get("laya", {})
    adapter = LayaDecisionAdapter(
        model_id=str(laya_cfg.get("model_id", "convaiinnovations/laya")),
        device=args.device,
        context_candles=int(laya_cfg.get("context_candles", 6)),
        revision=str(laya_cfg.get("model_revision") or "") or None,
    )
    ws_url = str(cfg.get("api_config", {}).get("public_ws_url", PUBLIC_WS_URL))
    candles_map, payout_map = asyncio.run(
        fetch_recon_bundle(symbols, count=args.candles, ws_url=ws_url, fallback_breakeven=args.breakeven)
    )
    rows = [
        evaluate_symbol_candles(
            sym,
            candles_map.get(sym, [])[-355:],
            adapter,
            cfg,
            breakeven=args.breakeven,
            payout_rate=payout_map.get(sym),
        )
        for sym in symbols
    ]
    wf_rows: list[dict[str, Any]] = []
    for sym in symbols:
        df = build_feature_table(candles_map.get(sym, []), cfg)
        wf_rows.extend(evaluate_walk_forward(sym, 60, df, payout_map.get(sym, 0.7825)))
    sys.stdout.write("=== RECON LAYA (INDICES DE VOLATILIDADE) ===\n")
    sys.stdout.write(format_recon_table(rows) + "\n\n")
    sys.stdout.write("=== WALK-FORWARD PURGADO M1 RISE/FALL (INDICES DE VOLATILIDADE) ===\n")
    sys.stdout.write(format_scan_table(wf_rows) + "\n")
    best = select_best_asset(rows)
    if args.apply and best is not None:
        apply_best_asset(settings_file, str(best["symbol"]))
        sys.stdout.write(f"RECON_SETTINGS_ATUALIZADO | anchor={best['symbol']} | symbols=[{best['symbol']}]\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
