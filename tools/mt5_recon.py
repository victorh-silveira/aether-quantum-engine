"""Benchmark Laya System 1 + indicadores completos sobre pares Forex reais do Deriv MT5."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import MetaTrader5

from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.linear_order import H1_INDICATOR_OVERRIDES
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter


DEFAULT_MT5_INDICES = (
    ("EURUSD", "EURUSD"),
    ("USDCHF", "USDCHF"),
    ("EURGBP", "EURGBP"),
    ("CADCHF", "CADCHF"),
    ("CHFJPY", "CHFJPY"),
    ("GBPCHF", "GBPCHF"),
    ("AUDCHF", "AUDCHF"),
    ("USDJPY", "USDJPY"),
    ("EURCHF", "EURCHF"),
    ("GBPUSD", "GBPUSD"),
)


def _eval_laya_symbol(
    adapter: LayaDecisionAdapter,
    settings: dict[str, Any],
    code: str,
    mt5_name: str,
    granularity: int,
    eval_bars: int,
    spread_bps: float,
    window_candles: int = 120,
) -> tuple[str, str, float, int, float, float, float] | None:
    """Avalia um indice MT5 via Laya + compute_indicators em barras fechadas."""
    tf_map = {
        300: MetaTrader5.TIMEFRAME_M5,
        900: MetaTrader5.TIMEFRAME_M15,
        1800: MetaTrader5.TIMEFRAME_M30,
        3600: MetaTrader5.TIMEFRAME_H1,
    }
    tf = tf_map.get(granularity, MetaTrader5.TIMEFRAME_M30)
    rates = MetaTrader5.copy_rates_from_pos(mt5_name, tf, 0, window_candles + eval_bars + 2)
    if rates is None or len(rates) < window_candles + 2:
        return None
    candles = [
        Candle(
            code,
            float(r["open"]),
            float(r["high"]),
            float(r["low"]),
            float(r["close"]),
            datetime.fromtimestamp(int(r["time"]), tz=UTC),
            int(r["time"]),
        )
        for r in rates[:-1]
    ]
    laya_cfg = settings.get("laya") if isinstance(settings.get("laya"), dict) else {}
    raw_ind = laya_cfg.get("indicators") if isinstance(laya_cfg.get("indicators"), dict) else None
    ind_cfg = {**(raw_ind or {}), **H1_INDICATOR_OVERRIDES} if granularity >= 1800 else raw_ind
    dh_cfg = settings.get("data_handler") if isinstance(settings.get("data_handler"), dict) else {}
    cycle_laya = {**laya_cfg, "indicators": ind_cfg} if ind_cfg is not None else laya_cfg
    cycle_settings = {**settings, "laya": cycle_laya, "data_handler": {**dh_cfg, "micro_granularity": granularity}}
    gross_list: list[float] = []
    start = max(window_candles, len(candles) - eval_bars - 1)
    for idx in range(start, len(candles) - 1):
        window = candles[idx - window_candles : idx]
        snap = compute_indicators(window, ind_cfg)
        dec = adapter._predict_sync(code, window, snap.to_dict(), cycle_settings)
        c0 = window[-1].close
        c1 = candles[idx].close
        if c0 <= 0.0 or c1 <= 0.0 or c1 == c0:
            continue
        sign = 1.0 if dec.direction is TradeDirection.CALL else -1.0
        gross_list.append(sign * math.log(c1 / c0) * 10000.0)
    if not gross_list:
        return None
    wr = (sum(1 for g in gross_list if g > 0.0) / len(gross_list)) * 100.0
    mean_g = sum(gross_list) / len(gross_list)
    return (code, mt5_name, spread_bps, len(gross_list), wr, mean_g, mean_g - spread_bps)


def main(argv: list[str] | None = None) -> int:
    """Executa benchmark Laya System 1 nos indices de volatilidade do Deriv MT5."""
    parser = argparse.ArgumentParser(description="Recon Laya System 1 nos indices de volatilidade do Deriv MT5.")
    parser.add_argument("--settings", default="config/settings.json")
    parser.add_argument("--granularity", type=int, default=3600)
    parser.add_argument("--window-candles", type=int, default=250)
    parser.add_argument("--eval-bars", type=int, default=50)
    args = parser.parse_args(argv)
    settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    laya_cfg = settings.get("laya") if isinstance(settings.get("laya"), dict) else {}
    adapter = LayaDecisionAdapter(
        model_id=str(laya_cfg.get("model_id", "convaiinnovations/laya")),
        device=str(laya_cfg.get("device", "auto")),
        context_candles=int(laya_cfg.get("context_candles", 6)),
        revision=laya_cfg.get("model_revision"),
        entry_window_seconds=float(laya_cfg.get("entry_window_seconds", 15.0)),
    )
    adapter._warmup_sync(settings)
    if not MetaTrader5.initialize():
        raise RuntimeError(f"Falha ao inicializar MT5: {MetaTrader5.last_error()}")
    try:
        for _, mt5_name in DEFAULT_MT5_INDICES:
            MetaTrader5.symbol_select(mt5_name)
        time.sleep(1.5)
        results = []
        for code, mt5_name in DEFAULT_MT5_INDICES:
            tick = MetaTrader5.symbol_info_tick(mt5_name)
            if tick is None or float(tick.bid) <= 0.0:
                continue
            spread_bps = ((float(tick.ask) - float(tick.bid)) / ((float(tick.bid) + float(tick.ask)) / 2.0)) * 10000.0
            item = _eval_laya_symbol(
                adapter, settings, code, mt5_name, args.granularity, args.eval_bars, spread_bps, args.window_candles
            )
            if item is not None:
                results.append(item)
        results.sort(key=lambda row: row[6], reverse=True)
        sys.stdout.write(
            f"{'Codigo':8s} | {'Ativo MT5':25s} | {'Spread':6s} | {'N':4s} | {'WR%':6s} | {'Gross':7s} | {'Net(bps)':8s}\n"
        )
        sys.stdout.write("-" * 80 + "\n")
        for code, name, sp, n_sel, wr, mg, net in results:
            sys.stdout.write(
                f"{code:8s} | {name:25s} | {sp:6.2f} | {n_sel:4d} | {wr:5.2f}% | {mg:+7.2f} | {net:+8.2f}\n"
            )
    finally:
        MetaTrader5.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
