"""Benchmark offline CPU vs GPU (RTX 4060 8 GB) para inferencia Laya (Fase 7)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def run_benchmark(*, device: str, precision: str, runs: int, warmup: int) -> dict[str, Any]:
    """Executa medicao sintetica de latencia p50/p95/p99 e VRAM quando disponivel."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        return {"device": device, "precision": precision, "available": False, "reason": "cuda_indisponivel"}
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    if precision not in dtype_map:
        raise ValueError(f"Precisao invalida: {precision}")
    dtype = dtype_map[precision]
    dev = torch.device(device)
    a = torch.randn((1024, 1024), device=dev, dtype=dtype)
    b = torch.randn((1024, 1024), device=dev, dtype=dtype)
    for _ in range(warmup):
        _ = a @ b
        if dev.type == "cuda":
            torch.cuda.synchronize()
    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = a @ b
        if dev.type == "cuda":
            torch.cuda.synchronize()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples_ms, dtype=np.float64)
    vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2)) if dev.type == "cuda" else 0.0
    return {
        "device": device,
        "precision": precision,
        "available": True,
        "runs": runs,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_vram_mb": vram_mb,
    }


def main() -> None:
    """Ponto de entrada CLI do benchmark de hardware."""
    parser = argparse.ArgumentParser(description="Benchmark CPU vs GPU (Laya / PyTorch).")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run_benchmark(device=args.device, precision=args.precision, runs=args.runs, warmup=args.warmup)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
