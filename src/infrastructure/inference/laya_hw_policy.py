"""Politica de fallback CPU/GPU, paridade de scores e sumario de benchmark Laya."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class HardwareBenchmarkSummary:
    """Metricas consolidadas de latencia por dispositivo e precisao."""

    device: str
    precision: str
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    fits_window: bool


@dataclass(frozen=True, slots=True)
class FallbackDecision:
    """Decisao estruturada sobre viabilidade do fallback para CPU."""

    allow_execution: bool
    device: str
    reason: str
    p99_ms: float
    window_ms: float


def evaluate_cpu_fallback(
    p99_ms: float,
    *,
    entry_window_seconds: float = 15.0,
    safety_margin_ratio: float = 0.8,
) -> FallbackDecision:
    """Libera fallback CPU apenas quando p99 cabe com folga na janela de decisao."""
    window_ms = float(entry_window_seconds) * 1000.0
    if not (isfinite(p99_ms) and p99_ms > 0.0):
        return FallbackDecision(
            allow_execution=False,
            device="abstain",
            reason="fallback_cpu_latencia_invalida",
            p99_ms=float(p99_ms),
            window_ms=window_ms,
        )
    budget_ms = window_ms * float(safety_margin_ratio)
    if p99_ms <= budget_ms:
        return FallbackDecision(
            allow_execution=True,
            device="cpu",
            reason="fallback_cpu_dentro_da_janela",
            p99_ms=float(p99_ms),
            window_ms=window_ms,
        )
    return FallbackDecision(
        allow_execution=False,
        device="abstain",
        reason="fallback_cpu_excede_janela",
        p99_ms=float(p99_ms),
        window_ms=window_ms,
    )


def compute_score_parity(
    reference_scores: Sequence[tuple[float, float]],
    candidate_scores: Sequence[tuple[float, float]],
) -> dict[str, float]:
    """Calcula diferenca media/maxima e divergencia de direcao frente a referencia."""
    if not reference_scores or len(reference_scores) != len(candidate_scores):
        raise ValueError("Sequencias de scores devem ser nao vazias e de mesmo tamanho")
    diffs: list[float] = []
    divergences = 0
    for (ref_c, ref_p), (cand_c, cand_p) in zip(reference_scores, candidate_scores, strict=True):
        diffs.append(max(abs(float(ref_c) - float(cand_c)), abs(float(ref_p) - float(cand_p))))
        ref_dir = "CALL" if ref_c >= ref_p else "PUT"
        cand_dir = "CALL" if cand_c >= cand_p else "PUT"
        if ref_dir != cand_dir:
            divergences += 1
    return {
        "mean_abs_diff": float(sum(diffs) / len(diffs)),
        "max_abs_diff": float(max(diffs)),
        "decision_divergence_rate": float(divergences / len(diffs)),
    }
