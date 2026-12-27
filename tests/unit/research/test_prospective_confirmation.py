"""Testes do pre-registro e avaliador de confirmacao prospectiva (Fase 9)."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

from src.research.reports.prospective_confirmation import (
    CalibrationBinInput,
    ProspectiveMetrics,
    evaluate_prospective_confirmation,
)
from src.shared.paths import repo_path
from tools import evaluate_prospective_confirmation as cli


def _passing_metrics() -> ProspectiveMetrics:
    """Constroi metricas simuladas que atendem integralmente os 9 criterios."""
    return ProspectiveMetrics(
        experiment_id="fase9-sim",
        artifact_digest="art-sha",
        manifest_digest="man-sha",
        observed_days=28,
        coverage=0.97,
        candidate_entries=340,
        ci95_low_return_per_cycle=0.015,
        return_per_cycle=0.032,
        candidate_brier=0.21,
        candidate_log_loss=0.61,
        baseline_brier=0.24,
        baseline_log_loss=0.66,
        laya_retained=True,
        calibration_bins=(
            CalibrationBinInput(count=220, mean_pred=0.58, empirical_rate=0.57),
            CalibrationBinInput(count=50, mean_pred=0.65, empirical_rate=0.40),
        ),
        max_drawdown_pct=0.014,
        p99_decision_ms=420.0,
        reconciliation_rate=1.0,
        unrecorded_critical_gaps=0,
    )


def test_preregistration_artifacts_exist_and_stay_pending_temporal() -> None:
    """Garante existencia do pre-registro com promocao automatica desativada."""
    raw = json.loads(repo_path("config", "protocols", "fase9_preregistration.json").read_text(encoding="utf-8"))
    assert raw["status"] == "ARTEFATO_CONGELADO_AGUARDANDO_28D"
    assert raw["artifact_hash"] != "PENDENTE_CONGELAMENTO_POS_SNAPSHOT_REAL"
    assert raw["automatic_promotion"] is False
    assert raw["min_ev_margin"] == 0.02
    assert raw["criteria"]["min_coverage"] == 0.95
    assert raw["criteria"]["min_entries"] == 300
    assert raw["criteria"]["max_ece"] == 0.03
    assert raw["criteria"]["min_ece_bin_support"] == 200
    assert raw["criteria"]["max_drawdown_pct"] == 0.02
    assert raw["criteria"]["max_p99_decision_ms"] == 10000.0
    assert raw["criteria"]["min_reconciliation_rate"] == 1.0
    assert repo_path("docs", "protocols", "FASE-9-PRE-REGISTRO-CONFIRMACAO-PROSPECTIVA.md").is_file()


def test_evaluate_prospective_confirmation_all_branches(tmp_path: Path) -> None:
    """Cobre aprovacao manual, todos os casos inconclusivos, rejeicoes e CLI."""
    base = _passing_metrics()
    ok = evaluate_prospective_confirmation(base)
    assert ok.status == "APROVADO_PARA_REVISAO_MANUAL"
    assert ok.automatic_promotion is False

    # Casos inconclusivos
    for mutated in (
        replace(base, artifact_digest=""),
        replace(base, observed_days=14),
        replace(base, coverage=0.90),
        replace(base, candidate_entries=250),
        replace(base, reconciliation_rate=0.98),
        replace(base, unrecorded_critical_gaps=1),
        replace(base, calibration_bins=(CalibrationBinInput(count=100, mean_pred=0.5, empirical_rate=0.5),)),
    ):
        res = evaluate_prospective_confirmation(mutated)
        assert res.status == "INCONCLUSIVO"
        assert res.automatic_promotion is False

    # Casos de rejeicao
    for mutated in (
        replace(base, ci95_low_return_per_cycle=0.0),
        replace(base, candidate_brier=0.25),
        replace(base, calibration_bins=(CalibrationBinInput(count=250, mean_pred=0.70, empirical_rate=0.55),)),
        replace(base, max_drawdown_pct=0.03),
        replace(base, p99_decision_ms=11000.0),
    ):
        res = evaluate_prospective_confirmation(mutated)
        assert res.status == "REJEITADO"
        assert res.automatic_promotion is False

    # Quando Laya nao e mantido, nao exige superar calibracao do baseline
    no_laya = evaluate_prospective_confirmation(replace(base, laya_retained=False, candidate_brier=0.30))
    assert no_laya.status == "APROVADO_PARA_REVISAO_MANUAL"

    # CLI end-to-end
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text(json.dumps(asdict(base)), encoding="utf-8")
    out_dir = tmp_path / "rep"
    rc = cli.main(["--metrics-json", str(metrics_file), "--output-dir", str(out_dir), "--report-id", "f9-rep"])
    assert rc == 0
    assert (out_dir / "f9-rep.json").is_file()
    assert (out_dir / "f9-rep.md").is_file()
