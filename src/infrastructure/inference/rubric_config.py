"""Carregador versionado de configuracao de rubrica e limiares de narrativa (Fase 3)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from src.shared.paths import repo_path


@dataclass(frozen=True, slots=True)
class RubricConfig:
    """Especificacao imutavel de rubrica contratual e limiares externos ao codigo."""

    rubric_version: str
    feature_version: str
    target: str
    thresholds: dict[str, float]
    rubric_hash: str = ""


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
    thresholds: dict[str, float] = {}
    for key, val in thresholds_raw.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not isfinite(float(val)):
            raise ValueError(f"Limiar invalido na rubrica: {key}={val!r}")
        thresholds[str(key)] = float(val)
    canonical = json.dumps(
        {
            "rubric_version": rubric_version,
            "feature_version": feature_version,
            "target": rubric_target,
            "thresholds": thresholds,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )
    rubric_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return RubricConfig(
        rubric_version=rubric_version,
        feature_version=feature_version,
        target=rubric_target,
        thresholds=thresholds,
        rubric_hash=rubric_hash,
    )
