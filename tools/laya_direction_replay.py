"""Compara direções do Laya sobre as mesmas 250 velas causais e sem simular ordens."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import types
from pathlib import Path

import numpy as np

from src.domain.indicators.technical_indicators import compute_indicators
from src.infrastructure.inference import laya_decision_adapter as current
from src.infrastructure.inference.laya_context import encode_laya_context, validate_laya_usage
from tools.laya_paired_inference import BARS, PERIOD, eligible_indices, load_agent
from tools.laya_paired_sources import CHECKPOINT
from tools.laya_paired_statistics import DaySamples
from tools.laya_skip_replay import load_candles


BASELINE = "1b349515bedb09eb6b50d92ce9d748a463eaf371"


def historical_module(name: str):
    """Carrega o código de referência a partir do objeto Git fixo."""
    path = f"src/infrastructure/inference/{name}.py"
    source = subprocess.check_output(["git", "show", f"{BASELINE}:{path}"])  # noqa: S603, S607
    module = types.ModuleType(f"referencia_{name}")
    exec(compile(source, path, "exec"), module.__dict__)  # noqa: S102
    return module


def infer(agent, module, windows, values, settings):
    """Aplica o mesmo agregador simétrico e a ordem invertida para cada estado."""
    questions = module._LAYA_QUESTIONS
    reverse = module.reverse_direction_questions(questions)
    texts, max_len = [], 0
    for bars, indicators in zip(windows, values, strict=True):
        state = module.build_laya_state("R_10", bars, indicators, settings, settings["laya"]["context_candles"])
        text, cp_len, _ = encode_laya_context(agent, state, questions)
        _, pc_len, _ = encode_laya_context(agent, state, reverse)
        texts.append(text)
        max_len = max(max_len, cp_len, pc_len)
    cp = agent.predict_batch(texts, questions, batch_size=len(texts), max_len=max_len)
    pc = agent.predict_batch(texts, reverse, batch_size=len(texts), max_len=max_len)
    rows = []
    for direct, reversed_, indicators in zip(cp, pc, values, strict=True):
        validate_laya_usage(direct)
        validate_laya_usage(reversed_)
        side, p_call, _, _ = current.average_symmetric_probs(direct, reversed_, indicators)
        rows.append((side.name, p_call))
    return rows


def summarize(rows, start, end):
    """Mede acerto e Brier entre os mesmos ciclos com fechamento diferente."""
    epochs, moves, old, new = zip(*rows, strict=True)
    valid = np.asarray(moves) != 0
    actual_call = np.asarray(moves) > 0
    result = {
        "ciclos": len(rows),
        "empates": int((~valid).sum()),
        "alvo": {"CALL": int((actual_call & valid).sum()), "PUT": int((~actual_call & valid).sum())},
        "variantes": {},
    }
    hits = []
    for name, predictions in (("anterior", old), ("nova", new)):
        sides, scores = zip(*predictions, strict=True)
        calls = np.asarray(sides) == "CALL"
        correct = (calls == actual_call) & valid
        hits.append(correct)
        wins_by_side = {"CALL": int((correct & calls).sum()), "PUT": int((correct & ~calls).sum())}
        result["variantes"][name] = {
            "calls": int(calls.sum()),
            "puts": int((~calls).sum()),
            "acertos_por_lado": wins_by_side,
            "acertos": int(correct.sum()),
            "acuracia": float(correct.sum() / valid.sum()) if valid.any() else None,
            "brier_call": float(np.square(np.asarray(scores)[valid] - actual_call[valid]).mean())
            if valid.any()
            else None,
        }
    result["corrigidos"] = int((hits[1] & ~hits[0]).sum())
    result["degradados"] = int((hits[0] & ~hits[1]).sum())
    result["ic95_delta_acuracia"] = None
    if len({e // 86400 for e, use in zip(epochs, valid, strict=True) if use}) >= 2:
        days = DaySamples.build(list(epochs), start, end)
        delta = days.counts @ days.daily(hits[1].astype(int) - hits[0].astype(int))
        n = days.counts @ days.daily(valid)
        result["ic95_delta_acuracia"] = np.quantile(delta / n, [0.025, 0.975]).tolist() if (n > 0).all() else None
    return result


def run(args):
    """Usa checkpoint local, relógio M5 e as mesmas barras nas duas variantes."""
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    if args.device == "cpu":
        import torch  # noqa: PLC0415

        torch.set_num_threads(2)
    baseline = historical_module("laya_decision_adapter")
    baseline.build_technical_narrative = historical_module("laya_narrative").build_technical_narrative
    settings = json.loads(Path("config/settings.json").read_bytes())
    candles = load_candles(args.candles)
    indices = eligible_indices(candles, args.start, args.end)
    if not indices or len(indices) != (args.end - args.start) // PERIOD:
        raise ValueError("O benchmark exige uma janela M5 completa")
    agent = load_agent(args.device)
    rows = []
    for offset in range(0, len(indices), args.batch_size):
        batch = indices[offset : offset + args.batch_size]
        windows = [candles[i - BARS + 1 : i + 1] for i in batch]
        values = [compute_indicators(bars, settings).to_dict() for bars in windows]
        old = infer(agent, baseline, windows, values, settings)
        new = infer(agent, current, windows, values, settings)
        rows.extend(
            (candles[i].epoch + PERIOD, candles[i + 1].close - candles[i].close, before, after)
            for i, before, after in zip(batch, old, new, strict=True)
        )
        if offset % (args.batch_size * 30) == 0:
            print(f"{len(rows)}/{len(indices)} ciclos", flush=True)
    return {
        "inicio": args.start,
        "fim_exclusivo": args.end,
        "checkpoint": CHECKPOINT,
        "referencia": BASELINE,
        "rubrica_nova": current.LAYA_RUBRIC_VERSION,
        "metricas": summarize(rows, args.start, args.end),
        "decisoes": rows,
    }


def main():
    """Grava comparações pareadas em JSON UTF-8."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candles", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("O lote precisa ser positivo")
    result = run(args)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
