"""Compara frequência e retorno de hipóteses de seleção em ciclos R_10 M5 congelados."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np

from tools.laya_paired_inference import BARS, PERIOD, eligible_indices, load_agent, score_batch
from tools.laya_paired_sources import CHECKPOINT, frozen_sources
from tools.laya_paired_statistics import DaySamples, Trades, paired
from tools.laya_shadow import scenario


POLICIES = ("atual", "corte_55", "sem_doji", "veto_contraimpulso", "sem_doji_com_veto")
PAYOUTS = (0.75, 0.78, 0.82)


def actions(sources, row, snapshot) -> tuple[bool, ...]:
    """Reaplica candidatos sobre a mesma direção e o mesmo score do Laya."""
    direction = sources.v4.TradeDirection[row["direction"]]
    p = row["probability"]
    p_call, p_put = (p, 1 - p) if direction.name == "CALL" else (1 - p, p)
    decision = sources.v4.LayaDecision("R_10", direction, p, p_call, p_put, p, 0.0, snapshot.to_dict())
    low = copy.deepcopy(sources.settings)
    low["laya"]["skip_policy"]["min_probability"] = 0.55
    no_doji = copy.deepcopy(sources.settings)
    no_doji["laya"]["skip_policy"]["min_body_atr"] = 0.0
    lower = not sources.policy.evaluate_laya_skip(decision, snapshot, low).should_skip
    without_doji = not sources.policy.evaluate_laya_skip(decision, snapshot, no_doji).should_skip
    allowed = not row["skip_full"]
    counter = scenario(snapshot, direction.name)
    return allowed, lower, without_doji, allowed and not counter, without_doji and not counter


def evaluate(rows: list[tuple], start: int, end: int) -> dict:
    """Mede captação, perdas e retorno com edge positivo e intervalos pareados."""
    epochs, probabilities, wins, actions_by_row = zip(*rows, strict=True)
    scores, wins = np.asarray(probabilities), np.asarray(wins)
    allowed = np.asarray(actions_by_row).T
    observed = np.ones(len(epochs), dtype=bool)
    days = DaySamples.build(list(epochs), start, end)
    result = {}
    for payout in PAYOUTS:
        edge = scores * (1 + payout) > 1
        returns = np.where(wins, payout, -1.0)
        portfolios = [Trades(observed, mask & edge, wins, scores, np.ones(len(epochs)), returns) for mask in allowed]
        baseline = portfolios[0]
        result[str(payout)] = {}
        for name, book in zip(POLICIES, portfolios, strict=True):
            summary, _ = book.evaluate(days, observed)
            summary["adicionados"] = int(np.count_nonzero(book.chosen & ~baseline.chosen))
            summary["retirados"] = int(np.count_nonzero(baseline.chosen & ~book.chosen))
            result[str(payout)][name] = {
                "resultado": summary,
                "comparacao": paired(baseline, book, days),
            }
    return result


def run(args) -> dict:
    """Infere a rubrica curta uma vez para comparar ablações de política."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    with frozen_sources() as sources:
        from tools.laya_skip_replay import load_candles  # noqa: PLC0415

        candles = load_candles(args.candles)
        indices = eligible_indices(candles, args.start, args.end)
        expected = (args.end - args.start) // PERIOD
        if len(indices) != expected or not indices:
            raise ValueError("A janela do experimento exige todos os ciclos e o aquecimento causal")
        agent = load_agent(args.device)
        results = []
        for offset in range(0, len(indices), args.batch_size):
            batch = indices[offset : offset + args.batch_size]
            windows = [candles[index - BARS + 1 : index + 1] for index in batch]
            signals = score_batch(agent, sources, windows, ("curta",))
            for i, bars, row in zip(batch, windows, signals, strict=True):
                move = candles[i + 1].close - candles[i].close
                win = move > 0 if row["direction"] == "CALL" else move < 0
                snapshot = sources.indicators.compute_indicators(bars, sources.settings)
                results.append((row["epoch"], row["probability"], win, actions(sources, row, snapshot)))
            if offset % (args.batch_size * 50) == 0:
                print(f"{len(results)}/{len(indices)} ciclos M5", flush=True)
    return {
        "checkpoint": CHECKPOINT,
        "inicio_utc": args.start,
        "fim_exclusivo_utc": args.end,
        "ciclos": len(results),
        "rotulo": "direção do fechamento seguinte, empate como loss",
        "resultados_por_payout": evaluate(results, args.start, args.end),
    }


def main() -> None:
    """Grava métricas e diferenças por payout em JSON UTF-8."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candles", required=True, type=Path)
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--end", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Lote deve ser positivo")
    with args.output.open("x", encoding="utf-8") as stream:
        result = run(args)
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
