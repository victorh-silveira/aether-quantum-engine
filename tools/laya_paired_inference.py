"""Compara três rubricas congeladas no mesmo R_10 M5 com predições pareadas retomáveis."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

from filelock import FileLock

from tools.laya_paired_sources import ANTERIOR, CHECKPOINT, V4, FrozenSources, frozen_sources


VARIANTS = ("anterior", "v4", "curta")
PERIOD = 300
BARS = 250


def eligible_indices(candles: list, start: int, end: int) -> list[int]:
    """Enumera épocas de decisão com 250 barras fechadas contíguas e rótulo observável."""
    if start >= end or start % PERIOD or end % PERIOD:
        raise ValueError("O intervalo [start, end) deve estar alinhado ao M5")
    return [
        i
        for i in range(BARS - 1, len(candles) - 1)
        if start <= candles[i].epoch + PERIOD < end
        and candles[i + 1].epoch - candles[i - BARS + 1].epoch == BARS * PERIOD
    ]


def load_agent(device: str):
    """Abre o snapshot local específico com o backend PyTorch empregado em produção."""
    import laya  # noqa: PLC0415

    return laya.load("convaiinnovations/laya", device=device, revision=CHECKPOINT, vegaml=False)


def manifest(args, sources: FrozenSources, device: str, n: int) -> dict:
    """Identifica o protocolo, os dados, o modelo e o ambiente numérico do checkpoint."""
    import torch  # noqa: PLC0415

    with args.candles.open("rb") as stream:
        candles_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "protocol": 1,
        "candles_sha256": candles_sha,
        "start": args.start,
        "end": args.end,
        "eligible_cycles": n,
        "window": BARS,
        "model": "convaiinnovations/laya",
        "revision": CHECKPOINT,
        "commits": {"anterior": ANTERIOR, "v4": V4, "curta": V4},
        "questions": sources.questions,
        "laya": version("laya"),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "device": device,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "batch_size": args.batch_size,
    }


def prediction_valid(row: dict, epoch: int, variant: str) -> bool:
    """Valida identidade, ordem temporal, escore e consistência das duas políticas."""
    return (
        row.get("epoch") == epoch
        and row.get("variant") == variant
        and row.get("direction") in ("CALL", "PUT")
        and isinstance(row.get("probability"), (int, float))
        and 0.5 <= row["probability"] <= 1
        and isinstance(row.get("skip_base"), bool)
        and isinstance(row.get("skip_full"), bool)
        and (not row["skip_base"] or row["skip_full"])
    )


def resume_at(output: Path, metadata: dict, epochs: list[int]) -> int:
    """Confere o prefixo salvo e recupera o último lote parcial após interrupção."""
    sidecar = Path(str(output) + ".manifest.json")
    if sidecar.is_file():
        if json.loads(sidecar.read_bytes()) != metadata:
            raise ValueError("Manifesto incompatível com a retomada")
    else:
        if output.exists():
            raise ValueError("Arquivo de predições existente sem manifesto")
        temporary = sidecar.with_suffix(".tmp")
        temporary.write_text(json.dumps(metadata, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        temporary.replace(sidecar)
    if not output.exists():
        return 0
    batch_rows = metadata["batch_size"] * len(VARIANTS)
    rows = checkpoint = 0
    with output.open("rb+") as handle:
        while line := handle.readline():
            if not line.endswith(b"\n"):
                break
            cycle, option = divmod(rows, len(VARIANTS))
            if cycle >= len(epochs) or not prediction_valid(json.loads(line), epochs[cycle], VARIANTS[option]):
                raise ValueError(f"Registro de retomada inválido na linha {rows + 1}")
            rows += 1
            if rows % batch_rows == 0 or rows == len(epochs) * len(VARIANTS):
                checkpoint = handle.tell()
        handle.truncate(checkpoint)
    return (
        min(rows // batch_rows * metadata["batch_size"], len(epochs))
        if rows != len(epochs) * len(VARIANTS)
        else len(epochs)
    )


def score_batch(agent, sources: FrozenSources, windows: list[list], variants: tuple[str, ...] = VARIANTS) -> list[dict]:
    """Calcula cada snapshot uma vez e lê as duas ordens da pergunta em todas as variantes."""
    snapshots = [sources.indicators.compute_indicators(bars, sources.settings) for bars in windows]
    indicators = [snapshot.to_dict() for snapshot in snapshots]
    rows_by_epoch = [[] for _ in windows]
    for variant in variants:
        builder = sources.anterior if variant == "anterior" else sources.v4
        forward = sources.questions[variant]
        reversed_q = sources.v4.reverse_direction_questions(forward)
        texts = []
        budget = 0
        for bars, values in zip(windows, indicators, strict=True):
            state = builder.build_laya_state(
                "R_10", bars, values, sources.settings, sources.settings["laya"]["context_candles"]
            )
            text, cp_size, _ = sources.context.encode_laya_context(agent, state, forward)
            _, pc_size, _ = sources.context.encode_laya_context(agent, state, reversed_q)
            texts.append(text)
            budget = max(budget, cp_size, pc_size)
        cp_batch = agent.predict_batch(texts, forward, batch_size=len(texts), max_len=budget)
        pc_batch = agent.predict_batch(texts, reversed_q, batch_size=len(texts), max_len=budget)
        for i, (cp, pc, snapshot) in enumerate(zip(cp_batch, pc_batch, snapshots, strict=True)):
            for raw in (cp, pc):
                sources.context.validate_laya_usage(raw)
                probabilities = raw["answers"]["direction"]["probabilities"]
                if (
                    set(probabilities) != {"CALL", "PUT"}
                    or not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values())
                    or sum(probabilities.values()) <= 0
                ):
                    raise ValueError("Probabilidades ausentes ou inválidas no checkpoint")
            direction, p_call, p_put, conf = sources.v4.average_symmetric_probs(cp, pc, indicators[i])
            prob = p_call if direction.name == "CALL" else p_put
            decision = sources.v4.LayaDecision("R_10", direction, prob, p_call, p_put, conf, 0.0, indicators[i])
            base = sources.policy.evaluate_laya_skip(decision, snapshot, sources.base_settings)
            full = sources.policy.evaluate_laya_skip(decision, snapshot, sources.settings)
            rows_by_epoch[i].append(
                {
                    "epoch": windows[i][-1].epoch + PERIOD,
                    "variant": variant,
                    "direction": direction.name,
                    "probability": prob,
                    "skip_base": base.should_skip,
                    "skip_full": full.should_skip,
                    "reason_base": base.reason,
                    "reason_full": full.reason,
                }
            )
    return [row for cycle in rows_by_epoch for row in cycle]


def run(args) -> None:
    """Executa o estudo local e persiste somente lotes inferidos por completo."""
    if args.batch_size < 1:
        raise ValueError("O tamanho do lote deve ser positivo")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    import torch  # noqa: PLC0415

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if version("laya") != "0.5.5":
        raise ValueError("O replay exige laya==0.5.5")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output) + ".lock", timeout=0), frozen_sources() as sources:
        from tools.laya_skip_replay import load_candles  # noqa: PLC0415

        candles = load_candles(args.candles)
        indices = eligible_indices(candles, args.start, args.end)
        epochs = [candles[i].epoch + PERIOD for i in indices]
        metadata = manifest(args, sources, device, len(epochs))
        first = resume_at(args.output, metadata, epochs)
        if not indices:
            raise ValueError("Amostra sem janelas M5 elegíveis")
        if first == len(epochs):
            return
        agent = load_agent(device)
        started = time.monotonic()
        last_report = started
        with args.output.open("ab") as stream:
            for offset in range(first, len(indices), args.batch_size):
                batch = indices[offset : offset + args.batch_size]
                windows = [candles[i - BARS + 1 : i + 1] for i in batch]
                rows = score_batch(agent, sources, windows)
                stream.write("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows).encode())
                stream.flush()
                os.fsync(stream.fileno())
                done = offset + len(batch)
                now = time.monotonic()
                if offset == first or now - last_report >= 60 or done == len(indices):
                    print(
                        f"Replay {done}/{len(indices)} ciclos | {(done - first) / (now - started):.2f} ciclos/s",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_report = now


def main() -> None:
    """Lê as fronteiras em epoch UTC e inicia a comparação pareada."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candles", required=True, type=Path)
    parser.add_argument("--start", required=True, type=int, help="Primeiro instante de decisão, inclusivo")
    parser.add_argument("--end", required=True, type=int, help="Fim exclusivo do período de decisões")
    parser.add_argument("--output", required=True, type=Path, help="Predições JSONL por ciclo e variante")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
