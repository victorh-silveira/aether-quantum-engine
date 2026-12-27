"""CLI para avaliar criterios pre-registrados da confirmacao prospectiva (Fase 9)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from src.research.reports.prospective_confirmation import (
    CalibrationBinInput,
    ProspectiveCriteria,
    ProspectiveMetrics,
    evaluate_prospective_confirmation,
    write_prospective_confirmation_report,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Le metricas consolidadas e emite veredito e relatorio Fase 9."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--metrics-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report-id", required=True)
    args = parser.parse_args(argv)

    raw = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    bins = tuple(
        CalibrationBinInput(
            count=int(b["count"]),
            mean_pred=float(b["mean_pred"]),
            empirical_rate=float(b["empirical_rate"]),
        )
        for b in raw.get("calibration_bins", ())
    )
    metrics = ProspectiveMetrics(
        experiment_id=str(raw["experiment_id"]),
        artifact_digest=str(raw["artifact_digest"]),
        manifest_digest=str(raw["manifest_digest"]),
        observed_days=int(raw["observed_days"]),
        coverage=float(raw["coverage"]),
        candidate_entries=int(raw["candidate_entries"]),
        ci95_low_return_per_cycle=float(raw["ci95_low_return_per_cycle"]),
        return_per_cycle=float(raw["return_per_cycle"]),
        candidate_brier=float(raw["candidate_brier"]),
        candidate_log_loss=float(raw["candidate_log_loss"]),
        baseline_brier=float(raw["baseline_brier"]),
        baseline_log_loss=float(raw["baseline_log_loss"]),
        laya_retained=bool(raw["laya_retained"]),
        calibration_bins=bins,
        max_drawdown_pct=float(raw["max_drawdown_pct"]),
        p99_decision_ms=float(raw["p99_decision_ms"]),
        reconciliation_rate=float(raw["reconciliation_rate"]),
        unrecorded_critical_gaps=int(raw["unrecorded_critical_gaps"]),
    )
    verdict = evaluate_prospective_confirmation(metrics, ProspectiveCriteria())
    json_path, md_path = write_prospective_confirmation_report(metrics, verdict, args.output_dir, args.report_id)
    print(json.dumps({**asdict(verdict), "json_path": str(json_path), "md_path": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
