"""Runtime integrado de sombra unificada, artefatos calibrados e EV conservador."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path
from typing import Any

from src.application.services.orchestrator.unified_shadow_engine import ParallelBoundaryInput, UnifiedShadowEngine
from src.application.services.orchestrator.unified_shadow_models import (
    ShadowArtifactBundle,
    build_feature_vector_and_hash,
    load_shadow_artifacts,
    predict_calibrated_from_artifact,
)
from src.domain.decision.ev_policy import CalibratedProbabilities, EvDecision, decide_by_conservative_ev
from src.domain.features.feature_vector import FeatureVector
from src.infrastructure.market.unified_shadow_store import UnifiedShadowStore
from src.research.training.artifact_store import LoadedModelArtifact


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
        indicators: FeatureVector | Mapping[str, float],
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

    def record_gap(self, boundary_epoch: int, reason: str, *, symbol: str = "R_10") -> list[dict[str, Any]]:
        """Registra e persiste fronteira com lacuna ou erro para contabilidade honesta."""
        inp = ParallelBoundaryInput(
            boundary_epoch=boundary_epoch,
            symbol=symbol,
            payout_net_call=0.0,
            payout_net_put=0.0,
            quote_age_seconds=0.0,
            raw_score_call=0.5,
            raw_score_put=0.5,
            calibrated_by_policy={"baseline_without_laya": None, "model_with_laya": None},
            artifact_errors=dict(self.bundle.errors),
            artifact_digests=dict(self.bundle.digests),
            feature_version=self.bundle.feature_version,
            feature_hash="",
            rubric_version=self.rubric_version,
            rubric_hash=self.rubric_hash,
            data_gap_reason=reason,
        )
        records = self.engine.evaluate_parallel_boundary(inp, max_quote_age_seconds=self.max_quote_age_seconds)
        self.store.upsert_records(records)
        return [r.to_dict() for r in records]

    def decide_demo_ev(
        self,
        *,
        indicators: FeatureVector | Mapping[str, float],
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
