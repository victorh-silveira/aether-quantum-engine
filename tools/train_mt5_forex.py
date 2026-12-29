"""Treino purgado e serializacao JSON pura dos modelos LogL2 Forex MT5."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import websockets
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.domain.decision.linear_logl2_policy import LinearLogL2Model, extract_linear_m15_features
from src.domain.models.market_data import Candle
from src.infrastructure.brokers.mt5_linear_broker import _DEFAULT_SYMBOL_MAP


PUBLIC_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"

_TF_LABELS = {300: "m5", 900: "m15", 1800: "m30", 3600: "h1", 14400: "h4"}

_FOREX_TP_BPS: dict[str, float] = {
    "EURUSD": 28.5,
    "USDCHF": 37.5,
    "EURGBP": 24.0,
    "CADCHF": 34.5,
    "CHFJPY": 36.6,
    "GBPCHF": 32.7,
    "AUDCHF": 60.9,
}

_FOREX_SPREAD_BPS: dict[str, float] = {
    "EURUSD": 0.9,
    "USDCHF": 0.7,
    "EURGBP": 0.8,
    "CADCHF": 2.1,
    "CHFJPY": 1.5,
    "GBPCHF": 1.6,
    "AUDCHF": 2.6,
}


def fetch_candles_mt5(symbol: str = "EURUSD", granularity: int = 3600, target: int = 20000) -> list[Candle]:
    """Coleta historico de velas fechadas diretamente do terminal Deriv MT5 local."""
    try:
        mt5 = importlib.import_module("MetaTrader5")
    except ImportError:
        return []
    tf_map = {
        60: mt5.TIMEFRAME_M1,
        300: mt5.TIMEFRAME_M5,
        900: mt5.TIMEFRAME_M15,
        1800: mt5.TIMEFRAME_M30,
        3600: mt5.TIMEFRAME_H1,
        14400: mt5.TIMEFRAME_H4,
        86400: mt5.TIMEFRAME_D1,
    }
    timeframe = tf_map.get(granularity)
    if timeframe is None or not mt5.initialize():
        return []
    try:
        broker_symbol = _DEFAULT_SYMBOL_MAP.get(symbol, symbol)
        mt5.symbol_select(broker_symbol)
        rates = mt5.copy_rates_from_pos(broker_symbol, timeframe, 0, target)
    finally:
        mt5.shutdown()
    if rates is None or len(rates) <= 1:
        return []
    candles = [
        Candle(
            symbol,
            float(r["open"]),
            float(r["high"]),
            float(r["low"]),
            float(r["close"]),
            datetime.fromtimestamp(int(r["time"]), tz=UTC),
            int(r["time"]),
        )
        for r in rates[:-1]
    ]
    candles.sort(key=lambda c: c.epoch)
    return candles


async def fetch_candles(
    symbol: str = "frxEURUSD",
    granularity: int = 3600,
    target: int = 20000,
    ws_url: str = PUBLIC_WS_URL,
    recv_timeout: float = 15.0,
) -> list[Candle]:
    """Coleta historico paginado de velas fechadas via WSS publico da Deriv."""
    all_c: list[Candle] = []
    seen: set[int] = set()
    end_ts: int | str = "latest"
    async with websockets.connect(ws_url, open_timeout=25) as ws:
        for _ in range(12):
            await ws.send(
                json.dumps(
                    {
                        "ticks_history": symbol,
                        "adjust_start_time": 1,
                        "count": 5000,
                        "end": str(end_ts),
                        "granularity": granularity,
                        "style": "candles",
                    }
                )
            )
            try:
                raw_msg = await asyncio.wait_for(ws.recv(), timeout=recv_timeout)
            except TimeoutError:
                if all_c:
                    break
                raise
            msg = json.loads(raw_msg)
            batch = msg.get("candles") or []
            if not batch:
                break
            fresh = [c for c in batch if int(c["epoch"]) not in seen]
            if not fresh:
                break
            for c in fresh:
                epoch = int(c["epoch"])
                seen.add(epoch)
                all_c.append(
                    Candle(
                        symbol,
                        float(c["open"]),
                        float(c["high"]),
                        float(c["low"]),
                        float(c["close"]),
                        datetime.fromtimestamp(epoch, tz=UTC),
                        epoch,
                    )
                )
            end_ts = int(batch[0]["epoch"]) - 1
            if len(all_c) >= target:
                break
    all_c.sort(key=lambda c: c.epoch)
    return all_c[:-1] if len(all_c) > 1 else []


def _simulate_tp_sl_72h(
    candles: list[Candle],
    entry_idx: int,
    direction: int,
    tp_bps: float,
    sl_bps: float,
    spread_bps: float,
    hold_bars: int = 72,
) -> float:
    """Simula contrato linear TP3x / SL1.5x (2:1) com horizonte maximo de 72h."""
    entry = float(candles[entry_idx].close)
    tp = entry * (1.0 + tp_bps / 10000.0) if direction == 1 else entry * (1.0 - tp_bps / 10000.0)
    sl = entry * (1.0 - sl_bps / 10000.0) if direction == 1 else entry * (1.0 + sl_bps / 10000.0)
    max_h = min(len(candles) - 1, entry_idx + hold_bars)
    for j in range(entry_idx + 1, max_h + 1):
        hi = float(candles[j].high)
        lo = float(candles[j].low)
        if (direction == 1 and lo <= sl) or (direction == -1 and hi >= sl):
            return (-sl_bps - spread_bps) / sl_bps
        if (direction == 1 and hi >= tp) or (direction == -1 and lo <= tp):
            return (tp_bps - spread_bps) / sl_bps
    exit_p = float(candles[max_h].close)
    raw_bps = ((exit_p - entry) / entry) * 10000.0 * direction
    return (raw_bps - spread_bps) / sl_bps


def train_and_export(
    candles: list[Candle],
    output_path: Path,
    *,
    symbol: str = "EURUSD",
    granularity: int = 3600,
    margin_threshold: float = 0.005,
) -> LinearLogL2Model:
    """Treina LogL2 nos primeiros 60%, avalia OOS 48h purgado e grava artefato JSON."""
    feats: list[tuple[float, ...]] = []
    targets: list[int] = []
    next_rets: list[float] = []
    candle_indices: list[int] = []
    for idx in range(50, len(candles) - 1):
        fv = extract_linear_m15_features(candles[idx - 50 : idx])
        if fv is None:
            continue
        c0 = float(candles[idx - 1].close)
        c1 = float(candles[idx].close)
        if c0 <= 0.0 or c1 <= 0.0 or c1 == c0:
            continue
        feats.append(fv)
        targets.append(1 if c1 > c0 else 0)
        next_rets.append(math.log(c1 / c0))
        candle_indices.append(idx - 1)

    x_arr = np.array(feats, dtype=np.float64)
    y_arr = np.array(targets, dtype=np.int64)
    r_arr = np.array(next_rets, dtype=np.float64)
    tr_end = int(len(y_arr) * 0.60)
    te_start = int(len(y_arr) * 0.80) + 50

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_arr[:tr_end])
    clf = LogisticRegression(C=0.1, max_iter=1000)
    clf.fit(x_tr, y_arr[:tr_end])

    tf_label = _TF_LABELS.get(granularity, f"{granularity}s")
    model = LinearLogL2Model(
        symbol=symbol,
        granularity_seconds=granularity,
        mean=tuple(float(v) for v in scaler.mean_),
        scale=tuple(float(v) for v in scaler.scale_),
        weights=tuple(float(v) for v in clf.coef_[0]),
        bias=float(clf.intercept_[0]),
        margin_threshold=margin_threshold,
        model_version=f"linear-{symbol.lower()}-{tf_label}-logl2-v1",
    )

    oos_probs = np.array([model.predict_proba_up(tuple(row)) for row in x_arr[te_start:]], dtype=np.float64)
    oos_rets = r_arr[te_start:]
    oos_indices = candle_indices[te_start:]
    mask = np.abs(oos_probs - 0.5) >= margin_threshold
    sel_n = int(np.sum(mask))
    if sel_n > 0:
        sig = np.where(oos_probs[mask] >= 0.5, 1.0, -1.0)
        wr_1h = float(np.mean(sig * oos_rets[mask] > 0.0)) * 100.0
        tp_bps = _FOREX_TP_BPS.get(symbol, 30.0)
        sl_bps = round(tp_bps * 0.5, 1)
        spread_bps = _FOREX_SPREAD_BPS.get(symbol, 1.0)
        limit_idx = len(candles) - 73
        rs_72h = [
            _simulate_tp_sl_72h(candles, c_idx, 1 if prob >= 0.5 else -1, tp_bps, sl_bps, spread_bps, 72)
            for c_idx, prob, keep in zip(oos_indices, oos_probs, mask, strict=True)
            if keep and c_idx <= limit_idx
        ]
        if rs_72h:
            arr_72 = np.array(rs_72h, dtype=np.float64)
            wins_sum = float(arr_72[arr_72 > 0.0].sum())
            loss_sum = float(abs(arr_72[arr_72 <= 0.0].sum()))
            pf_72h = wins_sum / loss_sum if loss_sum > 0.0 else 99.0
            wr_72h = float(np.mean(arr_72 > 0.0)) * 100.0
            ev_72h = float(np.mean(arr_72))
            sys.stdout.write(
                f"FOREX_OOS | symbol={symbol} | tf={tf_label} | N={len(arr_72)} | WR_1h={wr_1h:.2f}% | "
                f"TP={tp_bps:.1f}bps | SL={sl_bps:.1f}bps | WR_72h={wr_72h:.2f}% | PF_72h={pf_72h:.2f} | E[R]_72h={ev_72h:+.3f}\n"
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(model.to_dict(), indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(f"LINEAR_MODEL_SAVED | path={output_path}\n")
    return model


def main(argv: list[str] | None = None) -> int:
    """Executa coleta, treino purgado e exportacao do modelo linear MT5."""
    parser = argparse.ArgumentParser(description="Treina modelo LogL2 Forex MT5.")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--granularity", type=int, default=3600)
    parser.add_argument("--candles", type=int, default=20000)
    parser.add_argument("--margin", type=float, default=0.005)
    parser.add_argument("--source", choices=["auto", "mt5", "wss"], default="auto")
    parser.add_argument("--output", default="config/models/mt5_eurusd_h1_v1.json")
    args = parser.parse_args(argv)
    candles: list[Candle] = []
    if args.source in ("auto", "mt5"):
        candles = fetch_candles_mt5(symbol=args.symbol, granularity=args.granularity, target=args.candles)
    if len(candles) < 300 and args.source in ("auto", "wss"):
        candles = asyncio.run(fetch_candles(symbol=args.symbol, granularity=args.granularity, target=args.candles))
    train_and_export(
        candles,
        Path(args.output),
        symbol=args.symbol,
        granularity=args.granularity,
        margin_threshold=args.margin,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
