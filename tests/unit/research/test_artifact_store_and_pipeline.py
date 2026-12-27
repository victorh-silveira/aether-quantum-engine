"""Testes do armazenamento validado de artefatos, pipeline offline e CLI (Fase 4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.domain.features.feature_vector import CANONICAL_FEATURE_ORDER, FEATURE_VERSION
from src.research.calibration.multiclass_calibrator import TemperatureCalibrator
from src.research.datasets.parquet_exporter import write_dataset_snapshot
from src.research.training.artifact_store import (
    LoadedModelArtifact,
    _align_three_class_probs,
    load_model_artifact,
    save_model_artifact,
)
from src.research.training.models import build_candidate_estimator
from src.research.training.offline_pipeline import run_offline_pipeline
from tools import train_offline_pipeline


_SCHEMA_VERSION = "ds-m1-v1"


@pytest.mark.parametrize("estimator_name", ["logistic", "naive_bayes", "gbm"])
def test_artifact_save_load_parity_and_rejection(tmp_path: Path, estimator_name: str) -> None:
    """Garante paridade exata de probabilidades ao recarregar e rejeicao de artefato invalido."""
    rng = np.random.default_rng(1729)
    x = rng.normal(size=(60, 4))
    y = np.array([i % 3 for i in range(60)], dtype=np.int64)
    est = build_candidate_estimator(estimator_name, seed=1729)
    est.fit(x, y)
    cal = TemperatureCalibrator(temperature=1.2)

    expected_probs = cal.transform(est.predict_proba(x[:5]))
    art_dir = tmp_path / estimator_name
    save_model_artifact(
        art_dir,
        estimator=est,
        estimator_name=estimator_name,
        calibrator=cal,
        feature_order=["f1", "f2", "f3", "f4"],
        metadata={
            "artifact_version": "v1",
            "schema_version": _SCHEMA_VERSION,
            "feature_version": FEATURE_VERSION,
            "rubric_version": "contract-m1-v1",
            "model_revision": "rev1",
            "min_support": 10,
            "train_window": (60, 1800),
            "cal_window": (1860, 2700),
            "confirm_window": (2760, 3600),
            "metrics": {"log_loss": 0.9},
        },
    )
    loaded = load_model_artifact(
        art_dir,
        expected_feature_version=FEATURE_VERSION,
        expected_schema_version=_SCHEMA_VERSION,
    )
    assert np.allclose(expected_probs, loaded.predict_proba(x[:5]), atol=1e-9)

    with pytest.raises(ValueError, match="feature_version"):
        load_model_artifact(art_dir, expected_feature_version="fv-old", expected_schema_version=_SCHEMA_VERSION)
    with pytest.raises(ValueError, match="schema_version"):
        load_model_artifact(art_dir, expected_feature_version=FEATURE_VERSION, expected_schema_version="old")
    with pytest.raises(ValueError, match="Dimensao"):
        loaded.predict_proba(x[:2, :2])

    payload_file = art_dir / ("payload.joblib" if estimator_name == "gbm" else "payload.json")
    payload_file.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        load_model_artifact(art_dir, expected_feature_version=FEATURE_VERSION, expected_schema_version=_SCHEMA_VERSION)
    payload_file.unlink()
    with pytest.raises(ValueError, match="Payload"):
        load_model_artifact(art_dir, expected_feature_version=FEATURE_VERSION, expected_schema_version=_SCHEMA_VERSION)

    manifest_path = art_dir / "manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["digest"] = "0" * 64
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Digest"):
        load_model_artifact(art_dir, expected_feature_version=FEATURE_VERSION, expected_schema_version=_SCHEMA_VERSION)

    with pytest.raises(ValueError, match="ausente"):
        load_model_artifact(
            tmp_path / "missing",
            expected_feature_version=FEATURE_VERSION,
            expected_schema_version=_SCHEMA_VERSION,
        )


def test_artifact_logistic_binary_branch_and_unsupported_estimator(tmp_path: Path) -> None:
    """Cobre ramo binario de logistica e rejeicao de estimador nao suportado."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 2))
    y = np.array([i % 2 for i in range(20)], dtype=np.int64)
    est = build_candidate_estimator("logistic", seed=7)
    est.fit(x, y)
    cal = TemperatureCalibrator(temperature=1.0)
    art_dir = tmp_path / "bin_log"
    save_model_artifact(
        art_dir,
        estimator=est,
        estimator_name="logistic",
        calibrator=cal,
        feature_order=["f1", "f2"],
        metadata={
            "artifact_version": "v1",
            "schema_version": _SCHEMA_VERSION,
            "feature_version": FEATURE_VERSION,
            "rubric_version": "contract-m1-v1",
            "model_revision": "rev1",
            "min_support": 5,
            "train_window": (60, 600),
            "cal_window": (660, 900),
            "confirm_window": (960, 1200),
        },
    )
    loaded = load_model_artifact(
        art_dir, expected_feature_version=FEATURE_VERSION, expected_schema_version=_SCHEMA_VERSION
    )
    probs = loaded.predict_proba(x[:3])
    assert probs.shape == (3, 3)

    with pytest.raises(ValueError, match="Estimador nao suportado"):
        save_model_artifact(
            tmp_path / "bad",
            estimator=est,
            estimator_name="unknown",
            calibrator=cal,
            feature_order=["f1", "f2"],
            metadata={},
        )


def test_offline_pipeline_end_to_end_and_cli(tmp_path: Path) -> None:
    """Executa pipeline completo em snapshot Parquet multi-dia com baselines, ablacao e CLI."""
    rng = np.random.default_rng(1729)
    n = 120
    start = 1_764_000_000
    epochs = [start + (i // 40) * 86400 + (i % 40) * 60 for i in range(n)]
    decisions: list[dict[str, object]] = []
    quotes: list[dict[str, object]] = []
    labels: list[dict[str, object]] = []
    for idx, ep in enumerate(epochs):
        lbl = ("CALL", "PUT", "EMPATE")[idx % 3]
        dec_row: dict[str, object] = {
            "boundary_epoch": ep,
            "symbol": "R_10",
            "feature_version": FEATURE_VERSION,
            "feature_hash": "fh",
            "rubric_version": "contract-m1-v1",
            "rubric_hash": "rh",
            "narrative_hash": "nh",
            "score_call": 0.54 if idx % 2 == 0 else 0.46,
            "score_put": 0.46 if idx % 2 == 0 else 0.54,
            "direction": "CALL" if idx % 2 == 0 else "PUT",
            "decision_reason": "ok",
            "eligible": True,
        }
        for col in CANONICAL_FEATURE_ORDER:
            dec_row[col] = float(100.0 + idx * 0.1 + rng.normal(0.0, 0.2))
        decisions.append(dec_row)
        quotes.append(
            {
                "boundary_epoch": ep,
                "symbol": "R_10",
                "quote_requested_at_epoch": float(ep),
                "quote_captured_at_epoch": float(ep) + 0.5,
                "payout_net_call": 0.78,
                "payout_net_put": 0.78,
                "ask_call": 1.0,
                "ask_put": 1.0,
                "spot_call": 5000.0,
                "spot_put": 5000.0,
                "quote_valid": True,
            }
        )
        labels.append(
            {
                "boundary_epoch": ep,
                "symbol": "R_10",
                "proxy_label": lbl,
                "official_label": lbl,
                "tie_rule": "tie_loses_both_sides",
                "eligible": True,
                "ineligible_reason": "",
            }
        )

    snap_dir = tmp_path / "snapshot"
    write_dataset_snapshot(
        root_dir=snap_dir,
        experiment_id="exp-offline-1",
        symbol="R_10",
        tables={"decisions": decisions, "quotes": quotes, "labels": labels},
        start_epoch_utc=epochs[0],
        end_epoch_utc=epochs[-1],
        source="fixture",
        schema_version=_SCHEMA_VERSION,
        code_commit="abc",
        config_hash="cfg",
        feature_version=FEATURE_VERSION,
        rubric_version="contract-m1-v1",
        model_revision="rev1",
        expected_boundaries=len(epochs),
        observed_boundaries=len(decisions),
    )

    out_dir = tmp_path / "out"
    rc = train_offline_pipeline.main(
        [
            "--snapshot-dir",
            str(snap_dir),
            "--experiment-id",
            "exp-offline-1",
            "--output-dir",
            str(out_dir),
            "--min-support",
            "10",
            "--bootstrap-replicas",
            "100",
        ]
    )
    assert rc == 0
    details = json.loads((out_dir / "exp-offline-1_details.json").read_text(encoding="utf-8"))
    assert details["parity_ok"] is True
    assert details["selection_policy"] == "cal_log_loss_confirm_isolated"
    assert details["artifacts"]["champion"]["parity_ok"] is True
    assert details["artifacts"]["baseline"]["parity_ok"] is True
    assert details["artifacts"]["with_laya"]["parity_ok"] is True
    assert "dataset_coverage" in details and details["dataset_coverage"]["eligible_rows"] == len(decisions)
    assert "label_source_breakdown" in details
    assert "gap_as_loss_sensitivity" in details
    assert all("ece" in cal_info for cal_info in details["calibration"].values())
    assert "bootstrap_vs_abstain" in details
    assert "bootstrap_vs_without_laya" in details
    assert (out_dir / "exp-offline-1.md").is_file()
    report_data = json.loads((out_dir / "exp-offline-1.json").read_text(encoding="utf-8"))
    policy_names = {row["policy_name"] for row in report_data["evaluations"]}
    assert any(name.startswith("leave_out_") for name in policy_names)
    assert (out_dir / "artifact" / "manifest.json").is_file()
    assert (out_dir / "artifact_baseline" / "manifest.json").is_file()
    assert (out_dir / "artifact_with_laya" / "manifest.json").is_file()

    no_feat_dir = tmp_path / "no_feat"
    write_dataset_snapshot(
        root_dir=no_feat_dir,
        experiment_id="exp-empty",
        symbol="R_10",
        tables={
            "decisions": [
                {"boundary_epoch": ep, "score_call": 0.5, "score_put": 0.5, "eligible": True} for ep in epochs[:20]
            ],
            "quotes": quotes[:20],
            "labels": labels[:20],
        },
        start_epoch_utc=epochs[0],
        end_epoch_utc=epochs[19],
        source="fixture",
        schema_version=_SCHEMA_VERSION,
        code_commit="abc",
        config_hash="cfg",
        feature_version=FEATURE_VERSION,
        rubric_version="contract-m1-v1",
        model_revision="rev1",
        expected_boundaries=20,
        observed_boundaries=20,
        validate_schema=False,
    )
    with pytest.raises(ValueError, match="feature canonica"):
        run_offline_pipeline(no_feat_dir, "exp-empty", tmp_path / "out_empty")

    partial_feat_dir = tmp_path / "partial_feat"
    partial_decs = [
        {
            "boundary_epoch": ep,
            "ema_3": 100.0 + i * 0.1,
            "score_call": 0.55 if i % 2 == 0 else 0.45,
            "score_put": 0.45 if i % 2 == 0 else 0.55,
            "eligible": True,
        }
        for i, ep in enumerate(epochs)
    ]
    write_dataset_snapshot(
        root_dir=partial_feat_dir,
        experiment_id="exp-partial",
        symbol="R_10",
        tables={"decisions": partial_decs, "quotes": quotes, "labels": labels},
        start_epoch_utc=epochs[0],
        end_epoch_utc=epochs[-1],
        source="fixture",
        schema_version=_SCHEMA_VERSION,
        code_commit="abc",
        config_hash="cfg",
        feature_version=FEATURE_VERSION,
        rubric_version="contract-m1-v1",
        model_revision="rev1",
        expected_boundaries=len(epochs),
        observed_boundaries=len(epochs),
        validate_schema=False,
    )
    partial_res = run_offline_pipeline(
        partial_feat_dir, "exp-partial", tmp_path / "out_partial", min_support=5, bootstrap_replicas=10
    )
    assert partial_res["parity_ok"] is True

    from src.research.training.offline_pipeline_helpers import load_joined_dataset

    dup_dir = tmp_path / "dup_join"
    write_dataset_snapshot(
        root_dir=dup_dir,
        experiment_id="exp-dup",
        symbol="R_10",
        tables={"decisions": partial_decs, "quotes": [*quotes, quotes[0]], "labels": [*labels, labels[0]]},
        start_epoch_utc=epochs[0],
        end_epoch_utc=epochs[-1],
        source="fixture",
        schema_version=_SCHEMA_VERSION,
        code_commit="abc",
        config_hash="cfg",
        feature_version=FEATURE_VERSION,
        rubric_version="contract-m1-v1",
        model_revision="rev1",
        expected_boundaries=len(epochs),
        observed_boundaries=len(epochs),
        validate_schema=False,
        allow_duplicates=True,
    )
    assert load_joined_dataset(dup_dir).total_rows == len(epochs)


def test_artifact_edge_branches() -> None:
    """Cobre ramos defensivos de alinhamento de classes e ausencia de parametros."""
    aligned = _align_three_class_probs(np.array([[0.7, 0.3]]), [0, 99])
    assert aligned.shape == (1, 3)
    assert aligned[0, 0] > aligned[0, 1]

    from src.research.training.artifact_store import ModelArtifactManifest

    manifest = ModelArtifactManifest(
        artifact_version="v1",
        estimator_name="logistic",
        payload_format="json",
        payload_sha256="0" * 64,
        schema_version=_SCHEMA_VERSION,
        feature_version=FEATURE_VERSION,
        rubric_version="r1",
        model_revision="m1",
        feature_order=("f1", "f2"),
        classes=(0, 1, 2),
        temperature=1.0,
        min_support=5,
        train_window=(0, 1),
        cal_window=(2, 3),
        confirm_window=(4, 5),
        metrics={},
        digest="d",
    )
    broken = LoadedModelArtifact(
        manifest=manifest, model_params=None, estimator=None, calibrator=TemperatureCalibrator()
    )
    with pytest.raises(ValueError, match="Parametros do modelo ausentes"):
        broken.predict_raw_proba(np.zeros((1, 2)))
