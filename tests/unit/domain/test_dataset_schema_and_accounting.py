"""Testes unitarios do schema fechado, contabilidade de fronteiras e verificacao de arquivos."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from src.domain.research.dataset_manifest import build_dataset_manifest, verify_snapshot_files
from src.domain.research.dataset_schema import (
    calendar_expected_boundaries,
    compute_boundary_accounting,
    validate_table_rows,
)


def test_validate_table_rows_and_calendar_boundaries() -> None:
    """Rejeita tabela desconhecida, coluna ausente, NaN e rotulo invalido."""
    with pytest.raises(ValueError, match="Tabela desconhecida"):
        validate_table_rows("unknown", [])

    with pytest.raises(ValueError, match="Colunas obrigatorias ausentes"):
        validate_table_rows("decisions", [{"boundary_epoch": 60}])

    valid_label = {
        "boundary_epoch": 60,
        "symbol": "R_10",
        "proxy_label": "EMPATE",
        "official_label": "CALL",
        "tie_rule": "tie_loses_both_sides",
        "eligible": True,
        "ineligible_reason": "",
    }
    validate_table_rows("labels", [valid_label])

    with pytest.raises(ValueError, match="nao finito"):
        validate_table_rows("labels", [{**valid_label, "extra_num": float("nan")}])

    with pytest.raises(ValueError, match="Rotulo invalido"):
        validate_table_rows("labels", [{**valid_label, "proxy_label": "INVALID"}])

    dec_row = {
        "boundary_epoch": 60,
        "symbol": "R_10",
        "feature_version": "fv-m1-v1",
        "feature_hash": "fh",
        "rubric_version": "contract-m1-v1",
        "rubric_hash": "rh",
        "narrative_hash": "nh",
        "score_call": None,
        "score_put": None,
        "direction": "ABSTAIN",
        "decision_reason": "missing_features",
        "eligible": False,
    }
    validate_table_rows("decisions", [dec_row, dec_row], allow_duplicates=True)
    with pytest.raises(ValueError, match="Fronteiras duplicadas"):
        validate_table_rows("decisions", [dec_row, dec_row], allow_duplicates=False)

    with pytest.raises(ValueError, match="period_seconds"):
        calendar_expected_boundaries(60, 180, period_seconds=0)

    with pytest.raises(ValueError, match="end_epoch_utc"):
        calendar_expected_boundaries(180, 60)

    assert calendar_expected_boundaries(61, 180, period_seconds=60) == (120, 180)
    assert calendar_expected_boundaries(60, 180, period_seconds=60) == (60, 120, 180)


def test_boundary_accounting_detects_duplicates_gaps_and_ineligible() -> None:
    """Detecta lacunas, duplicidades e inelegiveis sem mascarar expected_boundaries."""
    expected = calendar_expected_boundaries(60, 240, period_seconds=60)
    decisions = [
        {"boundary_epoch": 60, "eligible": True},
        {"boundary_epoch": 60, "eligible": True},
        {"boundary_epoch": 120, "eligible": False},
    ]
    accounting = compute_boundary_accounting(expected, decisions)
    assert accounting.expected_boundaries == 4
    assert accounting.observed_boundaries == 2
    assert accounting.missing_boundaries == 2
    assert accounting.duplicate_boundaries == 1
    assert accounting.ineligible_boundaries == 1
    assert accounting.eligible_missing_boundaries == 2


def test_verify_snapshot_files_detects_tamper_and_missing_file(tmp_path: Path) -> None:
    """Valida digest do manifesto e hashes SHA-256 dos arquivos no disco."""
    parquet_file = tmp_path / "decisions" / "date=2026-12-26" / "part-000.parquet"
    parquet_file.parent.mkdir(parents=True, exist_ok=True)
    parquet_file.write_bytes(b"parquet-bytes")
    from hashlib import sha256

    digest_hex = sha256(b"parquet-bytes").hexdigest()
    manifest = build_dataset_manifest(
        experiment_id="exp-1",
        symbol="R_10",
        start_epoch_utc=60,
        end_epoch_utc=120,
        source="test",
        schema_version="dataset-m1-v2",
        code_commit="abc",
        config_hash="cfg",
        feature_version="fv-m1-v1",
        rubric_version="contract-m1-v1",
        model_revision="rev123",
        expected_boundaries=2,
        observed_boundaries=2,
        file_hashes={"decisions/date=2026-12-26/part-000.parquet": digest_hex},
        duplicate_boundaries=0,
        ineligible_boundaries=0,
        artifact_version="art-1",
        table_row_counts={"decisions": 2},
    )
    assert verify_snapshot_files(manifest, tmp_path) is True

    bad_manifest = dataclasses.replace(manifest, digest="0" * 64)
    assert verify_snapshot_files(bad_manifest, tmp_path) is False

    parquet_file.write_bytes(b"tampered")
    assert verify_snapshot_files(manifest, tmp_path) is False

    parquet_file.unlink()
    assert verify_snapshot_files(manifest, tmp_path) is False

    with pytest.raises(ValueError, match="Contagem"):
        build_dataset_manifest(
            experiment_id="exp-2",
            symbol="R_10",
            start_epoch_utc=60,
            end_epoch_utc=120,
            source="test",
            schema_version="dataset-m1-v2",
            code_commit="abc",
            config_hash="cfg",
            feature_version="fv-m1-v1",
            rubric_version="contract-m1-v1",
            model_revision="rev123",
            expected_boundaries=2,
            observed_boundaries=2,
            file_hashes={},
            duplicate_boundaries=-1,
        )
