"""Runtime integrado de sombra unificada, artefatos calibrados e EV conservador."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from src.application.services.orchestrator.unified_shadow_engine import (
    ParallelBoundaryInput,
    UnifiedShadowEngine,
)
from src.domain.decision.ev_policy import (
    CalibratedProbabilities,
    EvDecision,
    decide_by_conservative_ev,
    wilson_lower_bound,
)
from src.domain.features.feature_vector import FEATURE_VERSION, FeatureVector
from src.infrastructure.market.unified_shadow_store import UnifiedShadowStore
from src.research.training.artifact_store import LoadedModelArtifact, load_model_artifact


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
    schema_ver = str(us_cfg.get("schema_version") or "ds-m1-v1")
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


def build_feature_vector_and_hash(indicators: Mapping[str, float]) -> tuple[FeatureVector, str]:
    """Converte indicadores legados em FeatureVector canonico e calcula hash."""
    fv = FeatureVector.from_legacy_snapshot(indicators)
    payload = json.dumps(fv.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return fv, sha256(payload.encode("utf-8")).hexdigest()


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


class UnifiedShadowRuntime:
    """Orquestra FeatureVector, artefatos calibrados, sombra unificada e EV demo."""

    def __init__(
        self,
        *,
        engine: UnifiedShadowEngine,
        bundle: ShadowArtifactBundle,
        store: UnifiedShadowStore,
        max_quote_age_seconds: float,
        rubric_version: str,
        rubric_hash: str,
    ) -> None:
        """Inicializa runtime com motor, artefatos, persistencia e versoes."""
        self.engine = engine
        self.bundle = bundle
        self.store = store
        self.max_quote_age_seconds = float(max_quote_age_seconds)
        self.rubric_version = rubric_version
        self.rubric_hash = rubric_hash

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        rubric_version: str,
        rubric_hash: str,
        store_path: Path | None = None,
    ) -> UnifiedShadowRuntime:
        """Constroi runtime completo a partir do SSOT."""
        us_cfg = dict((config.get("laya") or {}).get("unified_shadow") or {})
        min_ev = float(us_cfg.get("min_ev_margin", 0.02))
        max_age = float(us_cfg.get("max_quote_age_seconds", 2.0))
        gates = tuple(int(g) for g in us_cfg.get("virtual_gate_thresholds", (0, 1, 2, 3)))
        target = Path(store_path or us_cfg.get("store_path") or "artifacts/unified_shadow/records.jsonl")
        return cls(
            engine=UnifiedShadowEngine(min_ev_margin=min_ev, virtual_gate_thresholds=gates),
            bundle=load_shadow_artifacts(config),
            store=UnifiedShadowStore(target),
            max_quote_age_seconds=max_age,
            rubric_version=rubric_version,
            rubric_hash=rubric_hash,
        )

    def _safe_predict(
        self,
        policy_name: str,
        artifact: LoadedModelArtifact | None,
        fv: FeatureVector,
        score_call: float,
        score_put: float,
    ) -> CalibratedProbabilities | None:
        """Prediz probabilidades calibradas ou registra falha em modo fail-closed."""
        if artifact is None:
            return None
        try:
            return predict_calibrated_from_artifact(artifact, fv, score_call=score_call, score_put=score_put)
        except Exception as exc:
            self.bundle.errors[policy_name] = f"artefato_invalido:{type(exc).__name__}"
            return None

    def observe_boundary(
        self,
        *,
        boundary_epoch: int,
        symbol: str,
        indicators: Mapping[str, float],
        score_call: float,
        score_put: float,
        payout_net_call: float,
        payout_net_put: float,
        quote_age_seconds: float,
        data_gap_reason: str | None = None,
    ) -> list[dict[str, Any]]:
        """Executa avaliacao paralela das politicas na fronteira e persiste registros."""
        fv, fv_hash = build_feature_vector_and_hash(indicators)
        cal_map = {
            "baseline_without_laya": self._safe_predict(
                "baseline_without_laya", self.bundle.baseline_artifact, fv, score_call, score_put
            ),
            "model_with_laya": self._safe_predict(
                "model_with_laya", self.bundle.model_artifact, fv, score_call, score_put
            ),
        }
        inp = ParallelBoundaryInput(
            boundary_epoch=boundary_epoch,
            symbol=symbol,
            payout_net_call=payout_net_call,
            payout_net_put=payout_net_put,
            quote_age_seconds=quote_age_seconds,
            raw_score_call=score_call,
            raw_score_put=score_put,
            calibrated_by_policy=cal_map,
            artifact_errors=dict(self.bundle.errors),
            artifact_digests=dict(self.bundle.digests),
            feature_version=fv.feature_version,
            feature_hash=fv_hash,
            rubric_version=self.rubric_version,
            rubric_hash=self.rubric_hash,
            data_gap_reason=data_gap_reason,
        )
        records = self.engine.evaluate_parallel_boundary(inp, max_quote_age_seconds=self.max_quote_age_seconds)
        self.store.upsert_records(records)
        return [r.to_dict() for r in records]

    def observe_observer_row(self, row: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Extrai campos da observacao do Observer e delega para observe_boundary."""
        pair, scores = row["pair"], row["original_scores"]
        return self.observe_boundary(
            boundary_epoch=int(row["epoch"]),
            symbol="R_10",
            indicators=row["indicators"],
            score_call=float(scores[0]),
            score_put=float(scores[1]),
            payout_net_call=float(pair["call"]["payout"]) - 1.0,
            payout_net_put=float(pair["put"]["payout"]) - 1.0,
            quote_age_seconds=max(0.0, float(row["latency"])),
        )

    def settle(self, boundary_epoch: int, prices: Sequence[tuple[int, float]] | None) -> list[dict[str, Any]]:
        """Liquida fronteira com ticks observados e persiste desfecho virtual."""
        entry_tick = prices[0][1] if prices else None
        exit_tick = prices[-1][1] if prices else None
        records = self.engine.settle_boundary(boundary_epoch, entry_tick, exit_tick)
        self.store.upsert_records(records)
        return [r.to_dict() for r in records]

    def bind_official(self, boundary_epoch: int, contract_id: int) -> None:
        """Persiste vinculo de contrato oficial para reconciliacao posterior."""
        self.store.record_official_link(boundary_epoch, contract_id)

    def decide_demo_ev(
        self,
        *,
        indicators: Mapping[str, float],
        score_call: float,
        score_put: float,
        payout_net_call: float,
        payout_net_put: float,
        quote_age_seconds: float,
        data_gap_reason: str | None = None,
    ) -> EvDecision:
        """Decide entrada demo via artefato calibrado; nunca usa score bruto como fallback."""
        if data_gap_reason:
            return EvDecision("ABSTAIN", f"lacuna_dados:{data_gap_reason}", 0.0, 0.0, 0.0, "fail_closed")
        if not (isfinite(quote_age_seconds) and 0.0 <= quote_age_seconds <= self.max_quote_age_seconds):
            return EvDecision("ABSTAIN", "cotacao_velha", 0.0, 0.0, 0.0, "fail_closed")
        if self.bundle.model_artifact is None:
            reason = self.bundle.errors.get("model_with_laya", "artefato_ausente")
            return EvDecision("ABSTAIN", reason, 0.0, 0.0, 0.0, "fail_closed")
        fv, _ = build_feature_vector_and_hash(indicators)
        probs = self._safe_predict("model_with_laya", self.bundle.model_artifact, fv, score_call, score_put)
        if probs is None:
            reason = self.bundle.errors.get("model_with_laya", "artefato_invalido")
            return EvDecision("ABSTAIN", reason, 0.0, 0.0, 0.0, "fail_closed")
        return decide_by_conservative_ev(
            probs,
            payout_call=payout_net_call,
            payout_put=payout_net_put,
            min_ev_margin=self.engine.min_ev_margin,
        )
