"""Testes unitarios do carregador versionado de rubrica."""

import json
from pathlib import Path

import pytest

from src.infrastructure.inference.rubric_config import load_rubric_config


def test_load_default_and_invalid_rubric(tmp_path: Path):
    """Carrega rubrica oficial e rejeita arquivos malformados."""
    cfg = load_rubric_config()
    assert cfg.rubric_version == "contract-m1-v1"
    assert cfg.feature_version == "fv-m1-v1"
    assert cfg.thresholds["adx_strong"] == 25.0

    bad_list = tmp_path / "list.json"
    bad_list.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="invalido"):
        load_rubric_config(bad_list)

    bad_fields = tmp_path / "missing.json"
    bad_fields.write_text(json.dumps({"rubric_version": "v1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="obrigatorios"):
        load_rubric_config(bad_fields)
