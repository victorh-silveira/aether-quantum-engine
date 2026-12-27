"""Testes unitarios da politica de fallback CPU/GPU, paridade de scores e JSONs reais."""

from __future__ import annotations

import json
import math

import pytest

from src.infrastructure.inference.laya_hw_policy import (
    HardwareBenchmarkSummary,
    compute_score_parity,
    evaluate_cpu_fallback,
)
from src.shared.paths import repo_path


def test_evaluate_cpu_fallback_boundaries() -> None:
    """Valida liberacao dentro da margem e bloqueio quando excede ou e invalido."""
    ok = evaluate_cpu_fallback(5388.92, entry_window_seconds=15.0, safety_margin_ratio=0.8)
    assert ok.allow_execution is True
    assert ok.device == "cpu"
    assert ok.reason == "fallback_cpu_dentro_da_janela"

    too_slow = evaluate_cpu_fallback(12500.0, entry_window_seconds=15.0, safety_margin_ratio=0.8)
    assert too_slow.allow_execution is False
    assert too_slow.device == "abstain"
    assert too_slow.reason == "fallback_cpu_excede_janela"

    invalid_nan = evaluate_cpu_fallback(math.nan)
    assert invalid_nan.allow_execution is False
    assert invalid_nan.reason == "fallback_cpu_latencia_invalida"

    invalid_zero = evaluate_cpu_fallback(0.0)
    assert invalid_zero.allow_execution is False
    assert invalid_zero.reason == "fallback_cpu_latencia_invalida"


def test_compute_score_parity_and_summary_dataclass() -> None:
    """Valida calculo de diferenca media/maxima, divergencia de direcao e erros."""
    summary = HardwareBenchmarkSummary("cuda", "bf16", 95.5, 95.8, 95.85, 95.86, fits_window=True)
    assert summary.fits_window is True

    same = compute_score_parity([(0.6, 0.4), (0.3, 0.7)], [(0.6, 0.4), (0.3, 0.7)])
    assert same == {"mean_abs_diff": 0.0, "max_abs_diff": 0.0, "decision_divergence_rate": 0.0}

    drifted = compute_score_parity([(0.55, 0.45), (0.30, 0.70)], [(0.45, 0.55), (0.32, 0.68)])
    assert drifted["max_abs_diff"] == pytest.approx(0.10)
    assert drifted["decision_divergence_rate"] == pytest.approx(0.50)

    with pytest.raises(ValueError, match="mesmo tamanho"):
        compute_score_parity([], [])
    with pytest.raises(ValueError, match="mesmo tamanho"):
        compute_score_parity([(0.5, 0.5)], [(0.5, 0.5), (0.6, 0.4)])


def test_real_benchmark_json_artifacts_match_contract() -> None:
    """Garante que os JSONs em docs/benchmarks contem medicoes reais do checkpoint Laya."""
    bench_dir = repo_path("docs", "benchmarks")
    for fname in (
        "laya_hw_cpu_fp32.json",
        "laya_hw_cuda_fp32.json",
        "laya_hw_cuda_fp16.json",
        "laya_hw_cuda_bf16.json",
    ):
        data = json.loads((bench_dir / fname).read_text(encoding="utf-8"))
        assert data["measurement_type"] == "real_laya_checkpoint"
        assert data["model_id"] == "convaiinnovations/laya"
        assert data["p99_ms"] > 0.0
        assert data["ram_rss_mb"] > 0.0
        env = data["environment"]
        assert env["python_version"] and env["torch_version"] and env["laya_version"]
        assert "fits_15s_window" in data
        assert "score_parity" in data

    pipe_data = json.loads((bench_dir / "pipeline_and_rust_benchmark.json").read_text(encoding="utf-8"))
    assert set(pipe_data["tabular_train_ms"]) == {"logistic", "naive_bayes", "gbm"}
    assert pipe_data["python_numpy_ring_vol_10k_ms"] > 0.0


def test_laya_adapter_enforces_cpu_fallback_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Garante que LayaDecisionAdapter._ensure_agent bloqueia fallback CPU acima da janela."""
    import sys
    from types import SimpleNamespace

    from src.infrastructure.inference.laya_decision_adapter import LayaDecisionAdapter

    load_calls: list[tuple[str, str]] = []
    fake_laya = SimpleNamespace(
        load=lambda model_id, device, **_kw: load_calls.append((model_id, device)) or SimpleNamespace()
    )
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "laya", fake_laya)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    blocked = LayaDecisionAdapter(device="auto", cpu_fallback_p99_ms=14000.0, entry_window_seconds=15.0)
    with pytest.raises(RuntimeError, match="fallback_cpu_excede_janela"):
        blocked._ensure_agent()
    assert load_calls == []

    allowed = LayaDecisionAdapter(device="auto", cpu_fallback_p99_ms=5000.0, entry_window_seconds=15.0)
    allowed._ensure_agent()
    assert load_calls == [("convaiinnovations/laya", "cpu")]
