"""Helpers de carga, persistencia e sensibilidade do pipeline offline (Fase 4)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.research.training.artifact_store import load_model_artifact, save_model_artifact
from src.research.training.baselines import (
    ContractLabel,
    PolicyEvaluation,
    apply_virtual_gate_actions,
    baseline_actions,
    evaluate_policy_actions,
    mean_reversion_actions,
    momentum_actions,
    raw_laya_actions,
)
from src.research.training.temporal_split import TemporalSplit


@dataclass(frozen=True, slots=True)
class LoadedDatasetBundle:
    """Dataset juntado com contabilidade de cobertura e origem dos rotulos."""

    df: pl.DataFrame
    total_rows: int
    eligible_rows: int
    ineligible_rows: int
    official_label_count: int
    proxy_label_count: int


def load_joined_dataset(snapshot_dir: Path) -> LoadedDatasetBundle:
    """Carrega decisions, quotes e labels deduplicados por boundary_epoch em ordem cronologica."""
    dec_df = pl.read_parquet(snapshot_dir / "decisions" / "date=*" / "*.parquet").unique(
        subset=["boundary_epoch"], keep="first"
    )
    quo_df = (
        pl.read_parquet(snapshot_dir / "quotes" / "date=*" / "*.parquet")
        .select(["boundary_epoch", "payout_net_call", "payout_net_put", "quote_valid"])
        .unique(subset=["boundary_epoch"], keep="first")
    )
    lbl_df = (
        pl.read_parquet(snapshot_dir / "labels" / "date=*" / "*.parquet")
        .select(["boundary_epoch", "proxy_label", "official_label", "eligible"])
        .unique(subset=["boundary_epoch"], keep="first")
    )
    joined = dec_df.join(quo_df, on="boundary_epoch", how="inner").join(lbl_df, on="boundary_epoch", how="inner")
    total_rows = joined.height
    df = joined.filter(pl.col("eligible")).sort("boundary_epoch")
    eligible_rows = df.height
    official_count = sum(1 for v in df["official_label"].to_list() if v is not None)
    proxy_count = eligible_rows - official_count
    return LoadedDatasetBundle(
        df=df,
        total_rows=total_rows,
        eligible_rows=eligible_rows,
        ineligible_rows=total_rows - eligible_rows,
        official_label_count=official_count,
        proxy_label_count=proxy_count,
    )


def save_and_verify_artifact(
    artifact_dir: Path,
    candidate: dict[str, Any],
    *,
    all_cols: list[str],
    x_confirm: np.ndarray,
    manifest_raw: dict[str, Any],
    artifact_ver: str,
    min_support: int,
    split: TemporalSplit,
) -> tuple[str, bool]:
    """Persiste artefato calibrado, recarrega com validacao e verifica paridade exata."""
    col_indices = candidate["col_indices"]
    cols = [all_cols[i] for i in col_indices]
    _, art_manifest = save_model_artifact(
        artifact_dir,
        estimator=candidate["estimator"],
        estimator_name=candidate["estimator_name"],
        calibrator=candidate["calibrator"],
        feature_order=cols,
        metadata={
            "artifact_version": artifact_ver,
            "schema_version": manifest_raw["schema_version"],
            "feature_version": manifest_raw["feature_version"],
            "rubric_version": manifest_raw["rubric_version"],
            "model_revision": manifest_raw["model_revision"],
            "min_support": min_support,
            "train_window": split.train_window,
            "cal_window": split.cal_window,
            "confirm_window": split.confirm_window,
            "metrics": {
                "log_loss_after": candidate["cal_summary"].log_loss_after,
                "brier_after": candidate["cal_summary"].brier_after,
                "ece": candidate["cal_summary"].ece,
                "confirm_return_per_cycle": candidate["evaluation"].return_per_cycle,
            },
        },
    )
    loaded = load_model_artifact(
        artifact_dir,
        expected_feature_version=str(manifest_raw["feature_version"]),
        expected_schema_version=str(manifest_raw["schema_version"]),
    )
    reloaded_probs = loaded.predict_proba(x_confirm[:, col_indices])
    parity_ok = bool(np.allclose(candidate["cal_probs_confirm"], reloaded_probs, atol=1e-9))
    return art_manifest.digest, parity_ok


def compute_gap_sensitivity(evaluation: PolicyEvaluation, *, missing_boundaries: int) -> dict[str, float | int]:
    """Penaliza lacunas elegiveis como perda unitaria para analise de sensibilidade."""
    missing = max(0, int(missing_boundaries))
    penalized_pnl = evaluation.pnl_units - float(missing)
    denom = max(1, evaluation.total_cycles + missing)
    return {
        "observed_pnl_units": evaluation.pnl_units,
        "missing_boundaries": missing,
        "penalized_pnl_units": penalized_pnl,
        "penalized_return_per_cycle": penalized_pnl / denom,
    }


def evaluate_standard_baselines(
    *,
    confirm_labels: list[ContractLabel],
    confirm_payouts_call: list[float],
    confirm_payouts_put: list[float],
    prev_rets: list[float],
    sc_calls: list[float],
    sc_puts: list[float],
) -> list[PolicyEvaluation]:
    """Avalia os baselines obrigatorios sobre o conjunto de confirmacao."""
    n = len(confirm_labels)
    return [
        evaluate_policy_actions("abstain", baseline_actions("abstain", n), confirm_labels, confirm_payouts_call),
        evaluate_policy_actions(
            "always_call", baseline_actions("always_call", n), confirm_labels, confirm_payouts_call
        ),
        evaluate_policy_actions(
            "always_put",
            baseline_actions("always_put", n),
            confirm_labels,
            confirm_payouts_call,
            payout_put_rates=confirm_payouts_put,
        ),
        evaluate_policy_actions(
            "momentum",
            momentum_actions(prev_rets),
            confirm_labels,
            confirm_payouts_call,
            payout_put_rates=confirm_payouts_put,
        ),
        evaluate_policy_actions(
            "mean_reversion",
            mean_reversion_actions(prev_rets),
            confirm_labels,
            confirm_payouts_call,
            payout_put_rates=confirm_payouts_put,
        ),
        evaluate_policy_actions(
            "laya_raw",
            raw_laya_actions(sc_calls, sc_puts),
            confirm_labels,
            confirm_payouts_call,
            payout_put_rates=confirm_payouts_put,
        ),
    ]


def evaluate_virtual_gates(
    champion: dict[str, Any],
    *,
    confirm_labels: list[ContractLabel],
    confirm_payouts_call: list[float],
    confirm_payouts_put: list[float],
) -> list[PolicyEvaluation]:
    """Avalia gates de 0/1/2/3 perdas virtuais consecutivas sobre o campeao."""
    return [
        evaluate_policy_actions(
            f"champion_gate_{g}",
            apply_virtual_gate_actions(champion["actions"], confirm_labels, threshold=g),
            confirm_labels,
            confirm_payouts_call,
            payout_put_rates=confirm_payouts_put,
        )
        for g in (0, 1, 2, 3)
    ]


def build_pipeline_details_payload(
    *,
    champion: dict[str, Any],
    artifacts_info: dict[str, dict[str, Any]],
    parity_ok: bool,
    bundle: LoadedDatasetBundle,
    manifest_raw: dict[str, Any],
    negative_result: bool,
    boot_vs_abstain: Any,
    boot_vs_without: Any,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Monta payload auditavel de calibracao, cobertura, sensibilidade e bootstrap."""
    missing_bounds = int(manifest_raw.get("missing_boundaries", 0))
    cal_details = {
        c["name"]: {
            "temperature": c["cal_summary"].temperature,
            "brier_before": c["cal_summary"].brier_before,
            "brier_after": c["cal_summary"].brier_after,
            "log_loss_before": c["cal_summary"].log_loss_before,
            "log_loss_after": c["cal_summary"].log_loss_after,
            "ece": c["cal_summary"].ece,
            "bins": [asdict(b) for b in c["cal_summary"].bins],
        }
        for c in candidates
    }
    return {
        "champion": champion["name"],
        "selection_policy": "cal_log_loss_confirm_isolated",
        "artifact_digest": artifacts_info["champion"]["digest"],
        "parity_ok": parity_ok,
        "artifacts": artifacts_info,
        "dataset_coverage": {
            "total_rows": bundle.total_rows,
            "eligible_rows": bundle.eligible_rows,
            "ineligible_rows": bundle.ineligible_rows,
            "expected_boundaries": int(manifest_raw.get("expected_boundaries", bundle.total_rows)),
            "missing_boundaries": missing_bounds,
        },
        "label_source_breakdown": {
            "official_label_count": bundle.official_label_count,
            "proxy_label_count": bundle.proxy_label_count,
        },
        "gap_as_loss_sensitivity": compute_gap_sensitivity(champion["evaluation"], missing_boundaries=missing_bounds),
        "negative_result": negative_result,
        "bootstrap_vs_abstain": asdict(boot_vs_abstain),
        "bootstrap_vs_without_laya": asdict(boot_vs_without),
        "calibration": cal_details,
    }
