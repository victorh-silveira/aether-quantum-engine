"""Carregamento da evidência offline para a coleta e a confirmação em demo."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.domain.models.laya_decision import LayaDecision
from src.domain.models.laya_execution import LayaEntryWindow, LayaExecutionMode
from src.infrastructure.inference.laya_study_protocol import study_profile


STUDY_SECONDS = 28 * 86400


@dataclass(frozen=True, slots=True)
class LayaStudyEvidence:
    """Vincula uma ordem demo de US$ 1 a uma janela e uma política congelada."""

    study_id: str
    account_id: str
    model_version: str
    mode: LayaExecutionMode
    prob_win: float | None = None
    prob_lower: float | None = None
    calibration_id: str | None = None


def _load(path: Path) -> dict[str, Any]:
    """Lê um artefato versionado do estudo."""
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Artefato Laya inválido")
    study_profile(result)
    return result


def _study_bounds(manifest: dict[str, Any]) -> tuple[int, int]:
    """Restringe a coleta a 28 dias inteiros em UTC."""
    start, end = manifest["start_epoch"], manifest["end_epoch"]
    if type(start) is not int or type(end) is not int or start % 86400 or end - start != STUDY_SECONDS:
        raise ValueError("Janela do estudo Laya inválida")
    return start, end


def laya_study_id(
    manifest_path: str | None, epoch: int, *, signal_period_seconds: int = 60, duration_seconds: int = 60
) -> str | None:
    """Identifica a janela de pesquisa mesmo quando nenhum sinal pôde ser avaliado."""
    if not manifest_path:
        return None
    try:
        manifest = _load(Path(manifest_path))
        start, end = _study_bounds(manifest)
        period, duration = study_profile(manifest)
        compatible = (period, duration) == (signal_period_seconds, duration_seconds)
        study = manifest["study_id"]
        return (
            study
            if compatible
            and isinstance(study, str)
            and study not in {"", "demo-live"}
            and start <= epoch < end
            and epoch % period == 0
            else None
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _valid_triage(triage: dict[str, Any], model: str, start: int, profile: tuple[int, int]) -> bool:
    """Confere origem, cronologia e resultado da triagem congelada."""
    _, triage_end = _study_bounds(triage)
    return (
        study_profile(triage) == profile
        and triage.get("source") == "demo_shadow"
        and triage.get("model_version") == model
        and triage.get("qualifies") is True
        and triage_end <= start
        and float(triage["return_ci95"][0]) > 0.0
    )


def _calibrated_evidence(
    evidence: LayaStudyEvidence, artifact: dict[str, Any], decision: LayaDecision, start: int, profile: tuple[int, int]
) -> LayaStudyEvidence | None:
    """Localiza uma única faixa amparada por contratos demo já liquidados."""
    identity = artifact.pop("calibration_id")
    digest = sha256(json.dumps(artifact, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    _, end = _study_bounds(artifact)
    if (
        identity != digest
        or artifact.get("source") != "broker_demo"
        or artifact.get("model_version") != evidence.model_version
        or artifact.get("symbol") != "R_10"
        or study_profile(artifact) != profile
        or not end <= start
        or not int(artifact["last_settlement_epoch"]) < start
    ):
        return None
    score = decision.prob_call if decision.direction.name == "CALL" else decision.prob_put
    rows = [
        row
        for row in artifact["bins"]
        if row["side"] == decision.direction.name
        and row["low"] <= score
        and (score < row["high"] or score == row["high"] == 1.0)
    ]
    if len(rows) != 1:
        return None
    row = rows[0]
    if row["count"] < 200 or row["days"] < 14 or not 0.0 <= row["p_lower"] <= row["p_win"] <= 1.0:
        return None
    return LayaStudyEvidence(
        evidence.study_id,
        evidence.account_id,
        evidence.model_version,
        evidence.mode,
        row["p_win"],
        row["p_lower"],
        identity,
    )


def laya_study_evidence(
    manifest_path: str | None,
    mode: LayaExecutionMode,
    decision: LayaDecision,
    window: LayaEntryWindow,
    *,
    duration_seconds: int = 60,
) -> LayaStudyEvidence | None:
    """Recusa ordens fora da janela, sem triagem ou sem respaldo contratual."""
    if not manifest_path or mode == "shadow" or decision.symbol != "R_10" or "@" not in decision.model_version:
        return None
    try:
        path = Path(manifest_path)
        manifest = _load(path)
        start, end = _study_bounds(manifest)
        profile = (window.granularity, duration_seconds)
        model, account, study = manifest["model_version"], manifest["account_id"], manifest["study_id"]
        if not (
            study_profile(manifest) == profile
            and window.closed_at % window.granularity == 0
            and model == decision.model_version
            and type(account) is str
            and account
            and type(study) is str
            and study
            and study != "demo-live"
            and start <= window.closed_at < end
        ):
            return None
        triage = _load(path.parent / manifest["triage_report"])
        if not _valid_triage(triage, model, start, profile):
            return None
        evidence = LayaStudyEvidence(study, account, model, mode)
        phase = manifest.get("phase")
        if mode == "demo_probe" and phase == "fit":
            return evidence
        if mode == "kelly" and phase == "confirm":
            return _calibrated_evidence(
                evidence, _load(path.parent / manifest["calibration"]), decision, start, profile
            )
    except (OSError, ArithmeticError, ValueError, KeyError, TypeError, IndexError):
        return None
    return None
