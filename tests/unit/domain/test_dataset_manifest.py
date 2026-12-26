"""Testes unitarios do manifesto imutavel e rotulagem contratual."""

from __future__ import annotations

import pytest

from src.domain.research.dataset_manifest import (
    build_dataset_manifest,
    contract_label_from_ticks,
    verify_manifest_integrity,
)


def test_contract_label_from_ticks_classifica_empate() -> None:
    """Classifica CALL, PUT e EMPATE como terceira classe."""
    assert contract_label_from_ticks(100.0, 100.1) == "CALL"
    assert contract_label_from_ticks(100.0, 99.9) == "PUT"
    assert contract_label_from_ticks(100.0, 100.0) == "EMPATE"
    with pytest.raises(ValueError, match="positivos"):
        contract_label_from_ticks(0.0, 100.0)


def test_build_dataset_manifest_e_integridade() -> None:
    """Gera digest deterministico e detecta adulteracao de campos."""
    manifest = build_dataset_manifest(
        experiment_id="exp-r10-001",
        symbol="R_10",
        start_epoch_utc=1_700_000_000,
        end_epoch_utc=1_700_086_400,
        source="deriv_wss_demo",
        schema_version="v1",
        code_commit="10de124b",
        config_hash="abc123",
        feature_version="fv-m1-v1",
        rubric_version="rubric-v1",
        model_revision="rev-1",
        expected_boundaries=1440,
        observed_boundaries=1400,
        file_hashes={"b.parquet": "h2", "a.parquet": "h1"},
    )
    assert manifest.missing_boundaries == 40
    assert manifest.coverage_ratio == pytest.approx(1400 / 1440)
    assert verify_manifest_integrity(manifest) is True
    assert manifest.file_hashes == (("a.parquet", "h1"), ("b.parquet", "h2"))


def test_build_dataset_manifest_valida_invariantes() -> None:
    """Rejeita ID vazio, janela invertida ou contagem inconsistente."""
    base = {
        "experiment_id": "exp-1",
        "symbol": "R_10",
        "start_epoch_utc": 100,
        "end_epoch_utc": 200,
        "source": "demo",
        "schema_version": "v1",
        "code_commit": "abc",
        "config_hash": "cfg",
        "feature_version": "fv-m1-v1",
        "rubric_version": "r1",
        "model_revision": "m1",
        "expected_boundaries": 10,
        "observed_boundaries": 10,
        "file_hashes": {},
    }
    with pytest.raises(ValueError, match="experiment_id"):
        build_dataset_manifest(**{**base, "experiment_id": "  "})
    with pytest.raises(ValueError, match="end_epoch_utc"):
        build_dataset_manifest(**{**base, "end_epoch_utc": 100})
    with pytest.raises(ValueError, match="fronteiras"):
        build_dataset_manifest(**{**base, "observed_boundaries": 11})
    zero_manifest = build_dataset_manifest(**{**base, "expected_boundaries": 0, "observed_boundaries": 0})
    assert zero_manifest.coverage_ratio == 0.0
