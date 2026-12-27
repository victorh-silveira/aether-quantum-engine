"""Avaliador deterministico dos criterios de confirmacao prospectiva (Fase 9)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


ProspectiveStatus = Literal["APROVADO_PARA_REVISAO_MANUAL", "REJEITADO", "INCONCLUSIVO"]


@dataclass(frozen=True, slots=True)
class ProspectiveCriteria:
    """Limiares pre-registrados para aprovacao, rejeicao ou inconclusao."""

    min_days: int = 28
    min_coverage: float = 0.95
    min_entries: int = 300
    min_ci95_low: float = 0.0
    require_better_calibration_than_baseline: bool = True
    max_ece: float = 0.03
    min_ece_bin_support: int = 200
    max_drawdown_pct: float = 0.02
    max_p99_decision_ms: float = 10_000.0
    min_reconciliation_rate: float = 1.0
    max_unrecorded_critical_gaps: int = 0


@dataclass(frozen=True, slots=True)
class CalibrationBinInput:
    """Faixa de confiabilidade observada na confirmacao prospectiva."""

    count: int
    mean_pred: float
    empirical_rate: float


@dataclass(frozen=True, slots=True)
class ProspectiveMetrics:
    """Metricas consolidadas dos 28 dias de confirmacao sem tuning."""

    experiment_id: str
    artifact_digest: str
    manifest_digest: str
    observed_days: int
    coverage: float
    candidate_entries: int
    ci95_low_return_per_cycle: float
    return_per_cycle: float
    candidate_brier: float
    candidate_log_loss: float
    baseline_brier: float
    baseline_log_loss: float
    laya_retained: bool
    calibration_bins: tuple[CalibrationBinInput, ...]
    max_drawdown_pct: float
    p99_decision_ms: float
    reconciliation_rate: float
    unrecorded_critical_gaps: int


@dataclass(frozen=True, slots=True)
class ProspectiveVerdict:
    """Veredito auditavel com promocao automatica sempre desabilitada."""

    status: ProspectiveStatus
    automatic_promotion: bool
    ece_supported_bins: float | None
    supported_bins_count: int
    checks: dict[str, bool]
    inconclusive_reasons: tuple[str, ...]
    rejection_reasons: tuple[str, ...]


def compute_supported_ece(
    bins: Sequence[CalibrationBinInput],
    *,
    min_support: int = 200,
) -> tuple[float | None, int]:
    """Calcula ECE ponderado apenas nas faixas com suporte minimo aprovado."""
    supported = [b for b in bins if b.count >= min_support]
    if not supported:
        return None, 0
    total = sum(b.count for b in supported)
    ece = sum(b.count * abs(b.mean_pred - b.empirical_rate) for b in supported) / total
    return float(ece), len(supported)


def evaluate_prospective_confirmation(
    metrics: ProspectiveMetrics,
    criteria: ProspectiveCriteria = ProspectiveCriteria(),
) -> ProspectiveVerdict:
    """Aplica todos os criterios pre-registrados sem permitir promocao automatica."""
    ece, supported_count = compute_supported_ece(metrics.calibration_bins, min_support=criteria.min_ece_bin_support)
    inconclusive: list[str] = []
    if not metrics.artifact_digest.strip() or not metrics.manifest_digest.strip():
        inconclusive.append("digests_ausentes")
    if metrics.observed_days < criteria.min_days:
        inconclusive.append(f"dias_insuficientes({metrics.observed_days}<{criteria.min_days})")
    if metrics.coverage < criteria.min_coverage:
        inconclusive.append(f"cobertura_insuficiente({metrics.coverage:.4f}<{criteria.min_coverage:.4f})")
    if metrics.candidate_entries < criteria.min_entries:
        inconclusive.append(f"entradas_insuficientes({metrics.candidate_entries}<{criteria.min_entries})")
    if metrics.reconciliation_rate < criteria.min_reconciliation_rate:
        inconclusive.append(f"reconciliacao_incompleta({metrics.reconciliation_rate:.4f})")
    if metrics.unrecorded_critical_gaps > criteria.max_unrecorded_critical_gaps:
        inconclusive.append(f"lacunas_criticas_nao_registradas({metrics.unrecorded_critical_gaps})")
    if ece is None:
        inconclusive.append(f"sem_faixa_ece_com_suporte({criteria.min_ece_bin_support})")

    cal_better = True
    if metrics.laya_retained and criteria.require_better_calibration_than_baseline:
        cal_better = (
            metrics.candidate_brier < metrics.baseline_brier and metrics.candidate_log_loss < metrics.baseline_log_loss
        )

    rejection: list[str] = []
    if metrics.ci95_low_return_per_cycle <= criteria.min_ci95_low:
        rejection.append(f"ic95_inferior_nao_positivo({metrics.ci95_low_return_per_cycle:.6f})")
    if not cal_better:
        rejection.append("calibracao_nao_supera_baseline_sem_laya")
    if ece is not None and ece > criteria.max_ece:
        rejection.append(f"ece_acima_do_limite({ece:.4f}>{criteria.max_ece:.4f})")
    if metrics.max_drawdown_pct > criteria.max_drawdown_pct:
        rejection.append(f"drawdown_acima_do_limite({metrics.max_drawdown_pct:.4f}>{criteria.max_drawdown_pct:.4f})")
    if metrics.p99_decision_ms > criteria.max_p99_decision_ms:
        rejection.append(
            f"p99_latencia_acima_do_limite({metrics.p99_decision_ms:.2f}>{criteria.max_p99_decision_ms:.2f})"
        )

    checks = {
        "digests_present": bool(metrics.artifact_digest.strip() and metrics.manifest_digest.strip()),
        "min_days": metrics.observed_days >= criteria.min_days,
        "min_coverage": metrics.coverage >= criteria.min_coverage,
        "min_entries": metrics.candidate_entries >= criteria.min_entries,
        "reconciliation_100pct": metrics.reconciliation_rate >= criteria.min_reconciliation_rate,
        "no_unrecorded_critical_gaps": metrics.unrecorded_critical_gaps <= criteria.max_unrecorded_critical_gaps,
        "ece_supported": ece is not None and ece <= criteria.max_ece,
        "ci95_low_positive": metrics.ci95_low_return_per_cycle > criteria.min_ci95_low,
        "calibration_better_than_baseline": cal_better,
        "max_drawdown": metrics.max_drawdown_pct <= criteria.max_drawdown_pct,
        "p99_latency": metrics.p99_decision_ms <= criteria.max_p99_decision_ms,
    }
    if inconclusive:
        status: ProspectiveStatus = "INCONCLUSIVO"
    elif rejection:
        status = "REJEITADO"
    else:
        status = "APROVADO_PARA_REVISAO_MANUAL"

    return ProspectiveVerdict(
        status=status,
        automatic_promotion=False,
        ece_supported_bins=ece,
        supported_bins_count=supported_count,
        checks=checks,
        inconclusive_reasons=tuple(inconclusive),
        rejection_reasons=tuple(rejection),
    )


def write_prospective_confirmation_report(
    metrics: ProspectiveMetrics,
    verdict: ProspectiveVerdict,
    output_dir: Path,
    report_id: str,
) -> tuple[Path, Path]:
    """Persiste relatorio JSON e Markdown mantendo promocao apenas manual."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{report_id}.json"
    md_path = output_dir / f"{report_id}.md"
    payload = {"metrics": asdict(metrics), "verdict": asdict(verdict)}
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    ece_str = f"{verdict.ece_supported_bins:.4f}" if verdict.ece_supported_bins is not None else "n/a"
    lines = [
        f"# Relatorio de Confirmacao Prospectiva ({report_id})",
        "",
        f"- **Status:** `{verdict.status}`",
        f"- **Promocao automatica:** `{verdict.automatic_promotion}`",
        f"- **Dias observados:** {metrics.observed_days} | **Cobertura:** {metrics.coverage:.2%}",
        f"- **Entradas:** {metrics.candidate_entries} | **IC95% inf. ret/ciclo:** {metrics.ci95_low_return_per_cycle:+.6f}",
        f"- **ECE faixas (>=200):** {ece_str} | **Drawdown max:** {metrics.max_drawdown_pct:.2%}",
        f"- **p99 latencia:** {metrics.p99_decision_ms:.2f} ms | **Reconciliacao:** {metrics.reconciliation_rate:.2%}",
        f"- **Motivos inconclusao:** {', '.join(verdict.inconclusive_reasons) or 'nenhum'}",
        f"- **Motivos rejeicao:** {', '.join(verdict.rejection_reasons) or 'nenhum'}",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
