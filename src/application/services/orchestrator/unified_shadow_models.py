"""Modelos de registro e entrada causal da sombra unificada."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Literal

from src.domain.decision.ev_policy import CalibratedProbabilities
from src.domain.research.dataset_manifest import ContractLabel


PolicyKind = Literal["abstain", "calibrated_ev", "reference_raw"]


@dataclass(frozen=True, slots=True)
class ShadowBoundaryEvent:
    """Snapshot causal compartilhado por todas as politicas em sombra."""

    boundary_epoch: int
    symbol: str
    payout_net_call: float
    payout_net_put: float
    probabilities_by_policy: Mapping[str, CalibratedProbabilities]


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
