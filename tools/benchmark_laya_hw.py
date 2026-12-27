"""Benchmark real do checkpoint Laya (CPU vs CUDA), pipeline tabular e Rust (Fase 7)."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import gc
import importlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.market_data import Candle
from src.infrastructure.inference.laya_context import encode_laya_context, rubric_version
from src.infrastructure.inference.laya_decision_adapter import (
    LayaDecisionAdapter,
    build_laya_state,
    reverse_direction_questions,
)
from src.infrastructure.inference.laya_hw_policy import compute_score_parity, evaluate_cpu_fallback
from src.infrastructure.inference.laya_rubric import laya_questions
from src.research.calibration.block_bootstrap import paired_day_block_bootstrap
from src.research.calibration.multiclass_calibrator import TemperatureCalibrator
from src.research.datasets.parquet_exporter import write_dataset_snapshot
from src.research.training.models import build_candidate_estimator
from src.shared.paths import repo_path


DEFAULT_FIXTURE_PATH = repo_path("docs", "benchmarks", "fixture_r10_m1_contexts.json")


def _process_rss_mb() -> float:
    """Mede memoria RSS do processo atual em MB sem depender de pacotes externos."""
    if sys.platform == "win32":
        wt = ctypes.wintypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wt.BOOL

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wt.DWORD),
                ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return float(counters.WorkingSetSize / (1024**2))
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return 0.0


def _collect_environment_info() -> dict[str, str]:
    """Coleta versoes reais de Python, PyTorch, CUDA, Laya e driver NVIDIA."""
    try:
        laya_ver = version("laya")
    except PackageNotFoundError:
        laya_ver = "unknown"
    gpu_driver = ""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.check_output(  # noqa: S603
                [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=5,
            )
            gpu_driver = out.strip().splitlines()[0].strip() if out.strip() else ""
        except Exception:
            gpu_driver = ""
    return {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda or ""),
        "laya_version": laya_ver,
        "platform": platform.platform(),
        "gpu_driver": gpu_driver,
    }


def build_representative_fixture(output_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Gera e persiste fixture deterministica de 255 velas M1 R_10 e 5 fronteiras."""
    rng = np.random.default_rng(1729)
    start_epoch = 1_764_000_000
    price = 5000.0
    candles: list[dict[str, Any]] = []
    for i in range(255):
        delta = float(rng.normal(0.0, 0.45))
        op = price
        cl = round(op + delta, 3)
        hi = round(max(op, cl) + abs(float(rng.normal(0.0, 0.2))), 3)
        lo = round(min(op, cl) - abs(float(rng.normal(0.0, 0.2))), 3)
        candles.append({"epoch": start_epoch + i * 60, "open": round(op, 3), "high": hi, "low": lo, "close": cl})
        price = cl
    payload = {
        "symbol": "R_10",
        "granularity_seconds": 60,
        "window_size": 250,
        "boundary_offsets": [250, 251, 252, 253, 254],
        "candles": candles,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _load_fixture_contexts(fixture_path: Path, config: dict[str, Any]) -> list[tuple[list[Candle], dict[str, float]]]:
    """Carrega janelas reais/representativas de 250 velas M1 e seus indicadores."""
    raw = (
        json.loads(fixture_path.read_text(encoding="utf-8"))
        if fixture_path.is_file()
        else build_representative_fixture(fixture_path)
    )
    all_candles = [
        Candle(
            symbol="R_10",
            epoch=int(c["epoch"]),
            time=datetime.fromtimestamp(int(c["epoch"]), tz=UTC),
            open=float(c["open"]),
            high=float(c["high"]),
            low=float(c["low"]),
            close=float(c["close"]),
        )
        for c in raw["candles"]
    ]
    contexts: list[tuple[list[Candle], dict[str, float]]] = []
    for end_idx in raw["boundary_offsets"]:
        window = all_candles[max(0, end_idx - 250) : end_idx]
        snap = compute_indicators(window, config)
        contexts.append((window, snap.to_dict()))
    return contexts


def _stats(values_ms: list[float]) -> dict[str, float]:
    """Calcula p50, p95, p99 e maximo em milissegundos."""
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def run_benchmark(
    *, device: str, precision: str, runs: int, warmup: int, fixture_path: Path = DEFAULT_FIXTURE_PATH
) -> dict[str, Any]:
    """Executa medicao real do checkpoint Laya fixado em CPU ou CUDA."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        return {
            "measurement_type": "real_laya_checkpoint",
            "device": device,
            "precision": precision,
            "available": False,
            "reason": "cuda_indisponivel",
        }
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    if precision not in dtype_map:
        raise ValueError(f"Precisao invalida: {precision}")
    settings = json.loads(repo_path("config", "settings.json").read_text(encoding="utf-8"))
    laya_cfg = settings["laya"]
    model_id = str(laya_cfg["model_id"])
    revision = str(laya_cfg["model_revision"])
    contexts = _load_fixture_contexts(fixture_path, settings)
    questions = laya_questions(60)
    rev_questions = reverse_direction_questions(questions)
    rubric = rubric_version(questions, rev_questions)

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    t_cold0 = time.perf_counter()
    adapter = LayaDecisionAdapter(
        model_id=model_id, revision=revision, device=device, context_candles=int(laya_cfg["context_candles"])
    )
    agent = adapter._ensure_agent()
    first_c, first_i = contexts[0]
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=dtype_map[precision])
        if dev.type == "cuda" and precision != "fp32"
        else nullcontext()
    )
    with amp_ctx:
        _ = adapter._predict_sync("R_10", first_c, first_i, settings)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    cold_start_ms = (time.perf_counter() - t_cold0) * 1000.0

    t_warm0 = time.perf_counter()
    for w_idx in range(warmup):
        c, ind = contexts[w_idx % len(contexts)]
        with amp_ctx:
            _ = adapter._predict_sync("R_10", c, ind, settings)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0

    tok_ms: list[float] = []
    sym_ms: list[float] = []
    full_ms: list[float] = []
    scores: list[tuple[float, float]] = []
    for r_idx in range(runs):
        c, ind = contexts[r_idx % len(contexts)]
        state = build_laya_state("R_10", c, ind, settings, adapter.context_candles)
        t_tok = time.perf_counter()
        ctx_str, max_cp, _ = encode_laya_context(agent, state, questions)
        _, max_pc, _ = encode_laya_context(agent, state, rev_questions)
        tok_ms.append((time.perf_counter() - t_tok) * 1000.0)
        max_len = max(max_cp, max_pc)

        t_sym = time.perf_counter()
        with amp_ctx:
            _ = agent.system_one(ctx_str, questions, max_len=max_len)
            _ = agent.system_one(ctx_str, rev_questions, max_len=max_len)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        sym_ms.append((time.perf_counter() - t_sym) * 1000.0)

        t_full = time.perf_counter()
        with amp_ctx:
            dec = adapter._predict_sync("R_10", c, ind, settings)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        full_ms.append((time.perf_counter() - t_full) * 1000.0)
        if r_idx < len(contexts):
            scores.append((float(dec.prob_call), float(dec.prob_put)))

    t_batch0 = time.perf_counter()
    for c, ind in contexts:
        with amp_ctx:
            _ = adapter._predict_sync("R_10", c, ind, settings)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    batch_s = max(1e-9, time.perf_counter() - t_batch0)
    full_stats = _stats(full_ms)
    fb = evaluate_cpu_fallback(full_stats["p99_ms"], entry_window_seconds=float(laya_cfg["entry_window_seconds"]))
    vram_alloc = float(torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
    vram_res = float(torch.cuda.max_memory_reserved(dev) / (1024**2)) if dev.type == "cuda" else 0.0

    result = {
        "measurement_type": "real_laya_checkpoint",
        "model_id": model_id,
        "model_revision": revision,
        "rubric_version": rubric,
        "device": device,
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "precision": precision,
        "available": True,
        "runs": runs,
        "warmup": warmup,
        "cold_start_ms": cold_start_ms,
        "warmup_ms": warmup_ms,
        "tokenization": _stats(tok_ms),
        "symmetric_passes": _stats(sym_ms),
        "full_decision": full_stats,
        "p50_ms": full_stats["p50_ms"],
        "p95_ms": full_stats["p95_ms"],
        "p99_ms": full_stats["p99_ms"],
        "max_ms": full_stats["max_ms"],
        "throughput_decisions_per_s": float(len(contexts) / batch_s),
        "ram_rss_mb": _process_rss_mb(),
        "vram_allocated_mb": vram_alloc,
        "vram_reserved_mb": vram_res,
        "fits_15s_window": full_stats["p99_ms"] <= float(laya_cfg["entry_window_seconds"]) * 1000.0,
        "fallback_decision": asdict(fb),
        "environment": _collect_environment_info(),
        "scores": [list(pair) for pair in scores],
    }
    del adapter, agent
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run_pipeline_and_rust_benchmark() -> dict[str, Any]:
    """Mede treino tabular, calibracao, bootstrap, exportacao Parquet, replay e Rust vs NumPy."""
    rng = np.random.default_rng(1729)
    x = rng.normal(0.0, 1.0, size=(300, 12))
    y = rng.integers(0, 3, size=300)
    train_ms: dict[str, float] = {}
    for est_name in ("logistic", "naive_bayes", "gbm"):
        t0 = time.perf_counter()
        est = build_candidate_estimator(est_name, seed=1729).fit(x, y)
        probs = est.predict_proba(x)
        train_ms[est_name] = (time.perf_counter() - t0) * 1000.0

    t_cal = time.perf_counter()
    TemperatureCalibrator().fit(probs, y)
    cal_ms = (time.perf_counter() - t_cal) * 1000.0

    days = [f"2026-12-{1 + (i // 30):02d}" for i in range(300)]
    t_boot = time.perf_counter()
    paired_day_block_bootstrap(days, rng.normal(0.0, 1.0, size=300).tolist(), [0.0] * 300, replicas=500, seed=1729)
    boot_ms = (time.perf_counter() - t_boot) * 1000.0

    rows = [{"boundary_epoch": 1_764_000_000 + i * 60, "v": float(i)} for i in range(300)]
    with tempfile.TemporaryDirectory() as tmp:
        t_parq = time.perf_counter()
        write_dataset_snapshot(
            root_dir=Path(tmp),
            experiment_id="bench",
            symbol="R_10",
            tables={"decisions": rows},
            start_epoch_utc=rows[0]["boundary_epoch"],
            end_epoch_utc=rows[-1]["boundary_epoch"],
            source="benchmark",
            schema_version="ds-m1-v1",
            code_commit="bench",
            config_hash="bench",
            feature_version="fv-m1-v1",
            rubric_version="contract-m1-v1",
            model_revision="bench",
            expected_boundaries=300,
            observed_boundaries=300,
            validate_schema=False,
        )
        parquet_ms = (time.perf_counter() - t_parq) * 1000.0

    prices = np.cumsum(rng.normal(0.0, 0.2, size=10_000)) + 5000.0
    t_py = time.perf_counter()
    ring: deque[tuple[int, float]] = deque(maxlen=256)
    for idx, p in enumerate(prices):
        ring.append((idx, float(p)))
    arr = np.asarray([p for _, p in ring], dtype=np.float64)
    _ = float(np.sqrt(np.sum(np.diff(np.log(arr)) ** 2)))
    py_numpy_ms = (time.perf_counter() - t_py) * 1000.0

    rust_ms: float | None = None
    rust_built = False
    try:
        rust_mod = importlib.import_module("aether_core")
        rust_built = True
        t_rs = time.perf_counter()
        rb = rust_mod.RustRingBuffer(256)
        for idx, p in enumerate(prices):
            rb.push_tick(idx, float(p))
        _ = rust_mod.compute_realized_volatility_rust(rb.get_prices_array(256))
        rust_ms = (time.perf_counter() - t_rs) * 1000.0
    except ImportError:
        rust_built = False

    return {
        "tabular_train_ms": train_ms,
        "calibration_ms": cal_ms,
        "bootstrap_500_ms": boot_ms,
        "parquet_export_ms": parquet_ms,
        "python_numpy_ring_vol_10k_ms": py_numpy_ms,
        "rust_extension_built": rust_built,
        "rust_ring_vol_10k_ms": rust_ms,
    }


def main() -> None:
    """Ponto de entrada CLI do benchmark real de hardware, pipeline e Rust."""
    parser = argparse.ArgumentParser(description="Benchmark real CPU vs GPU (Laya), pipeline e Rust.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--cpu-runs", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--suite", choices=["single", "all"], default="single")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out_dir = repo_path("docs", "benchmarks")
    if args.suite == "all":
        specs = [
            ("cuda", "fp32", out_dir / "laya_hw_cuda_fp32.json"),
            ("cuda", "fp16", out_dir / "laya_hw_cuda_fp16.json"),
            ("cuda", "bf16", out_dir / "laya_hw_cuda_bf16.json"),
            ("cpu", "fp32", out_dir / "laya_hw_cpu_fp32.json"),
        ]
        cpu_runs = args.cpu_runs if args.cpu_runs is not None else args.runs
        results = {
            f"{d}_{p}": run_benchmark(
                device=d, precision=p, runs=(cpu_runs if d == "cpu" else args.runs), warmup=args.warmup
            )
            for d, p, _ in specs
        }
        ref_scores = [tuple(x) for x in results["cuda_fp32"].get("scores", [])]
        for d, p, path in specs:
            res = results[f"{d}_{p}"]
            if ref_scores and res.get("scores"):
                res["score_parity"] = compute_score_parity(ref_scores, [tuple(x) for x in res["scores"]])
            path.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        pipe_res = run_pipeline_and_rust_benchmark()
        (out_dir / "pipeline_and_rust_benchmark.json").write_text(
            json.dumps(pipe_res, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "hardware": {
                        k: {
                            m: v[m]
                            for m in (
                                "p50_ms",
                                "p95_ms",
                                "p99_ms",
                                "max_ms",
                                "fits_15s_window",
                                "vram_allocated_mb",
                                "score_parity",
                            )
                            if m in v
                        }
                        for k, v in results.items()
                    },
                    "pipeline_and_rust": pipe_res,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    result = run_benchmark(device=args.device, precision=args.precision, runs=args.runs, warmup=args.warmup)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
