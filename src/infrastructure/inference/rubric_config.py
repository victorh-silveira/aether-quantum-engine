"""Carregador versionado de configuracao de rubrica e limiares de narrativa (Fase 3)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.shared.paths import repo_path


@dataclass(frozen=True, slots=True)
class RubricConfig:
    """Especificacao imutavel de rubrica contratual e limiares externos ao codigo."""

    rubric_version: str
    feature_version: str
    target: str
    thresholds: dict[str, float]


def load_rubric_config(path: Path | None = None) -> RubricConfig:
    """Carrega e valida arquivo JSON de rubrica versionada."""
    target = path if path is not None else repo_path("config", "rubrics", "contract_m1_v1.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Arquivo de rubrica invalido")
    rubric_version = str(raw.get("rubric_version", "")).strip()
    feature_version = str(raw.get("feature_version", "")).strip()
    rubric_target = str(raw.get("target", "")).strip()
    thresholds_raw = raw.get("thresholds")
    if not rubric_version or not feature_version or not rubric_target or not isinstance(thresholds_raw, dict):
        raise ValueError("Campos obrigatorios ausentes na configuracao de rubrica")
    thresholds = {str(k): float(v) for k, v in thresholds_raw.items()}
    return RubricConfig(
        rubric_version=rubric_version,
        feature_version=feature_version,
        target=rubric_target,
        thresholds=thresholds,
    )
