"""Coleta pública das velas fechadas usadas na comparação pareada das rubricas M5."""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import polars as pl
import websockets


PERIOD = 300
WARMUP = 250
PUBLIC_WS = "wss://api.derivws.com/trading/v1/options/ws/public"


async def collect(start: int, end: int) -> pl.DataFrame:
    """Baixa o aquecimento e as velas-alvo, exigindo OHLC válido em cada fronteira."""
    if not 0 < start < end <= time.time() or start % PERIOD or end % PERIOD:
        raise ValueError("A janela exige fronteiras M5 encerradas e ordenadas.")
    first = start - WARMUP * PERIOD
    rows = []
    async with websockets.connect(PUBLIC_WS, max_size=8_000_000, open_timeout=20) as ws:
        for page_start in range(first, end, 2000 * PERIOD):
            page_end = min(page_start + 2000 * PERIOD, end)
            query = {
                "ticks_history": "R_10",
                "style": "candles",
                "granularity": PERIOD,
                "start": page_start,
                "end": page_end - 1,
                "count": (page_end - page_start) // PERIOD,
            }
            await ws.send(json.dumps(query))
            reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            if "error" in reply:
                raise ValueError(f"Falha no histórico público: {reply['error'].get('code')}")
            page = sorted(reply["candles"], key=lambda bar: int(bar["epoch"]))
            epochs = [int(bar["epoch"]) for bar in page]
            if epochs != list(range(page_start, page_end, PERIOD)):
                raise ValueError(f"Janela pública incompleta ou duplicada no epoch {page_start}.")
            for epoch, bar in zip(epochs, page, strict=True):
                opening, high, low, close = (float(bar[key]) for key in ("open", "high", "low", "close"))
                if not all(math.isfinite(value) for value in (opening, high, low, close)) or not (
                    0 < low <= min(opening, close) <= max(opening, close) <= high
                ):
                    raise ValueError(f"OHLC inválido em {epoch}.")
                rows.append(("R_10", PERIOD, epoch, opening, high, low, close))
    return pl.DataFrame(rows, schema=["symbol", "granularity", "epoch", "open", "high", "low", "close"], orient="row")


def main() -> None:
    """Publica o Parquet somente após verificar todos os intervalos da coleta."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=int, help="Primeira decisão em epoch UTC.")
    parser.add_argument("--end", required=True, type=int, help="Fim exclusivo em epoch UTC.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = asyncio.run(collect(args.start, args.end))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.write_parquet(args.output)
    print(f"Velas fechadas: {data.height}, incluindo {WARMUP} de aquecimento.")


if __name__ == "__main__":
    main()
