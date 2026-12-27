"""Modelos de registro e entrada causal da sombra unificada."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.domain.decision.ev_policy import CalibratedProbabilities, wilson_lower_bound
from src.domain.features.feature_vector import FEATURE_VERSION, FeatureVector
from src.domain.research.dataset_manifest import ContractLabel
from src.domain.research.dataset_schema import DATASET_SCHEMA_VERSION
from src.research.training.artifact_store import LoadedModelArtifact, load_model_artifact


PolicyKind = Literal["abstain", "calibrated_ev", "reference_raw"]


@dataclass(frozen=True, slots=True)
class ShadowBoundaryEvent:
    """Snapshot causal compartilhado por todas as politicas em sombra."""

    boundary_epoch: int
    symbol: str
    payout_net_call: float
    payout_net_put: float
    probabilities_by_policy: Mapping[str, CalibratedProbabilities]
    feature_version: str = ""
    rubric_version: str = ""
    feature_hash: str = ""
    rubric_hash: str = ""


@dataclass(frozen=True, slots=True)
class ParallelBoundaryInput:
    """Entrada causal compartilhada para avaliacao paralela de politicas e gates."""

    boundary_epoch: int
    symbol: str
    payout_net_call: float
    payout_net_put: float
    quote_age_seconds: float
    raw_score_call: float
    raw_score_put: float
    calibrated_by_policy: Mapping[str, CalibratedProbabilities | None]
    artifact_errors: Mapping[str, str]
    artifact_digests: Mapping[str, str]
    feature_version: str
    feature_hash: str
    rubric_version: str
    rubric_hash: str
    data_gap_reason: str | None = None


@dataclass(slots=True)
class ShadowPolicyRecord:
    """Registro auditavel por fronteira, politica e limiar de gate virtual."""

    boundary_epoch: int
    symbol: str
    policy: str
    gate_threshold: int
    policy_kind: PolicyKind
    p_call: float | None
    p_put: float | None
    p_tie: float | None
    p_call_lower: float | None
    p_put_lower: float | None
    raw_score_call: float
    raw_score_put: float
    payout_net_call: float
    payout_net_put: float
    quote_age_seconds: float
    ev_call: float | None
    ev_put: float | None
    selected_ev: float | None
    min_ev_margin: float
    action: str
    reason: str
    gate_losses_before: int
    gate_losses_after: int
    label: ContractLabel | None = None
    virtual_pnl: float | None = None
    official_contract_id: int | None = None
    official_label: str | None = None
    official_pnl: float | None = None
    official_agreement: bool | None = None
    gap_reason: str | None = None
    artifact_version: str = ""
    artifact_digest: str = ""
    feature_version: str = ""
    feature_hash: str = ""
    rubric_version: str = ""
    rubric_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serializa registro completo em dicionario JSON-compativel."""
        return asdict(self)


def build_base_record(
    inp: ParallelBoundaryInput,
    *,
    policy: str,
    threshold: int,
    policy_kind: PolicyKind,
    min_ev_margin: float,
    losses_before: int,
    action: str,
    reason: str,
    probs: CalibratedProbabilities | None = None,
    ev_call: float | None = None,
    ev_put: float | None = None,
    selected_ev: float | None = None,
    artifact_version: str = "",
) -> ShadowPolicyRecord:
    """Constroi registro padronizado preservando versoes, hashes e limites."""
    return ShadowPolicyRecord(
        boundary_epoch=int(inp.boundary_epoch),
        symbol=inp.symbol,
        policy=policy,
        gate_threshold=threshold,
        policy_kind=policy_kind,
        p_call=None if probs is None else probs.p_call,
        p_put=None if probs is None else probs.p_put,
        p_tie=None if probs is None else probs.p_tie,
        p_call_lower=None if probs is None else probs.p_call_lower,
        p_put_lower=None if probs is None else probs.p_put_lower,
        raw_score_call=float(inp.raw_score_call),
        raw_score_put=float(inp.raw_score_put),
        payout_net_call=float(inp.payout_net_call),
        payout_net_put=float(inp.payout_net_put),
        quote_age_seconds=float(inp.quote_age_seconds),
        ev_call=ev_call,
        ev_put=ev_put,
        selected_ev=selected_ev,
        min_ev_margin=min_ev_margin,
        action=action,
        reason=reason,
        gate_losses_before=losses_before,
        gate_losses_after=losses_before,
        gap_reason=inp.data_gap_reason,
        artifact_version=artifact_version,
        artifact_digest=inp.artifact_digests.get(policy, ""),
        feature_version=inp.feature_version,
        feature_hash=inp.feature_hash,
        rubric_version=inp.rubric_version,
        rubric_hash=inp.rubric_hash,
    )


def common_precheck_reason(inp: ParallelBoundaryInput, max_quote_age_seconds: float) -> str | None:
    """Valida integridade causal compartilhada antes de qualquer decisao."""
    if inp.data_gap_reason:
        return f"lacuna_dados:{inp.data_gap_reason}"
    if not (isfinite(inp.quote_age_seconds) and 0.0 <= inp.quote_age_seconds <= max_quote_age_seconds):
        return "cotacao_velha"
    if not (
        isfinite(inp.payout_net_call)
        and isfinite(inp.payout_net_put)
        and inp.payout_net_call > 0.0
        and inp.payout_net_put > 0.0
    ):
        return "payout_invalido"
    return None


@dataclass(slots=True)
class ShadowArtifactBundle:
    """Conjunto validado de artefatos (baseline sem Laya e modelo com Laya)."""

    baseline_artifact: LoadedModelArtifact | None
    model_artifact: LoadedModelArtifact | None
    errors: dict[str, str]
    digests: dict[str, str]
    feature_version: str
    schema_version: str


def _load_one_artifact(
    raw_dir: str,
    *,
    expected_feature_version: str,
    expected_schema_version: str,
) -> tuple[LoadedModelArtifact | None, str | None]:
    """Carrega artefato validado em modo fail-closed."""
    cleaned = raw_dir.strip()
    if not cleaned:
        return None, "artefato_ausente"
    try:
        loaded = load_model_artifact(
            Path(cleaned),
            expected_feature_version=expected_feature_version,
            expected_schema_version=expected_schema_version,
        )
        return loaded, None
    except Exception as exc:
        return None, f"artefato_invalido:{type(exc).__name__}"


def load_shadow_artifacts(config: Mapping[str, Any]) -> ShadowArtifactBundle:
    """Carrega artefatos de sombra e demo a partir do SSOT."""
    us_cfg = dict((config.get("laya") or {}).get("unified_shadow") or {})
    schema_ver = str(us_cfg.get("schema_version") or DATASET_SCHEMA_VERSION)
    feature_ver = str(us_cfg.get("feature_version") or FEATURE_VERSION)
    loaded_map: dict[str, LoadedModelArtifact | None] = {}
    errors: dict[str, str] = {}
    digests: dict[str, str] = {}
    for policy, key in (("baseline_without_laya", "baseline_artifact_dir"), ("model_with_laya", "model_artifact_dir")):
        art, err = _load_one_artifact(
            str(us_cfg.get(key) or ""),
            expected_feature_version=feature_ver,
            expected_schema_version=schema_ver,
        )
        loaded_map[policy] = art
        if err is not None:
            errors[policy] = err
        else:
            digests[policy] = art.manifest.digest  # type: ignore[union-attr]
    return ShadowArtifactBundle(
        baseline_artifact=loaded_map["baseline_without_laya"],
        model_artifact=loaded_map["model_with_laya"],
        errors=errors,
        digests=digests,
        feature_version=feature_ver,
        schema_version=schema_ver,
    )


def build_feature_vector_and_hash(indicators: FeatureVector | Mapping[str, float]) -> tuple[FeatureVector, str]:
    """Converte indicadores em FeatureVector canonico e calcula hash deterministico."""
    fv = FeatureVector.from_canonical_or_legacy(indicators, strict_canonical=True, strict_legacy=False)
    return fv, fv.feature_hash()


def _conservative_prob_lower(p_cal: float, support: int, *, z: float = 1.96, min_support: int = 30) -> float:
    """Aplica piso amostral de Wilson sobre probabilidade calibrada com suporte minimo."""
    if support < min_support or support <= 0:
        return 0.0
    wins = int(round(p_cal * support))
    return min(float(p_cal), wilson_lower_bound(wins, support, z=z))


def predict_calibrated_from_artifact(
    artifact: LoadedModelArtifact,
    fv: FeatureVector,
    *,
    score_call: float,
    score_put: float,
) -> CalibratedProbabilities:
    """Prediz probabilidades calibradas CALL/PUT/EMPATE na ordem exata do artefato."""
    fv_map = fv.to_dict()
    fv_map["score_call"] = float(score_call)
    fv_map["score_put"] = float(score_put)
    row = [float(fv_map[col]) for col in artifact.manifest.feature_order]
    probs = artifact.predict_proba(np.asarray([row], dtype=np.float64))[0]
    p_call, p_put, p_tie = float(probs[0]), float(probs[1]), float(probs[2])
    total = p_call + p_put + p_tie
    p_call /= total
    p_put /= total
    p_tie /= total
    support = int(artifact.manifest.min_support)
    return CalibratedProbabilities(
        p_call=p_call,
        p_put=p_put,
        p_tie=p_tie,
        p_call_lower=_conservative_prob_lower(p_call, support, min_support=support),
        p_put_lower=_conservative_prob_lower(p_put, support, min_support=support),
        artifact_version=artifact.manifest.artifact_version,
    )
