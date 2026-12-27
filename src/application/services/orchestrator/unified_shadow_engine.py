"""Motor unificado de sombra para comparacao pareada de politicas na mesma fronteira."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.application.services.orchestrator.unified_shadow_models import (
    ParallelBoundaryInput,
    PolicyKind,
    ShadowBoundaryEvent,
    ShadowPolicyRecord,
    build_base_record,
    common_precheck_reason,
)
from src.domain.decision.ev_policy import EvDecision, decide_by_conservative_ev
from src.domain.research.dataset_manifest import contract_label_from_ticks


__all__ = (
    "ParallelBoundaryInput",
    "PolicyKind",
    "ShadowBoundaryEvent",
    "ShadowPolicyRecord",
    "UnifiedShadowEngine",
    "VirtualGateBook",
)


@dataclass(slots=True)
class VirtualGateBook:
    """Estado de perdas virtuais consecutivas por politica e limiar de gate."""

    threshold: int
    consecutive_losses: int = 0

    def allows(self) -> bool:
        """Retorna True quando o gate virtual libera avaliacao economica."""
        return self.threshold <= 0 or self.consecutive_losses >= self.threshold

    def record_outcome(self, *, won: bool) -> None:
        """Atualiza contador de perdas virtuais consecutivas."""
        self.consecutive_losses = 0 if won else self.consecutive_losses + 1


@dataclass(slots=True)
class UnifiedShadowEngine:
    """Executa multiplas politicas EV conservador em paralelo nas mesmas fronteiras."""

    min_ev_margin: float = 0.02
    virtual_gate_thresholds: tuple[int, ...] = (0, 1, 2, 3)
    decisions: list[tuple[int, str, int, EvDecision]] = field(default_factory=list)
    records: list[ShadowPolicyRecord] = field(default_factory=list)
    _gates: dict[tuple[str, int], VirtualGateBook] = field(default_factory=dict)

    def _gate_for(self, policy: str, threshold: int) -> VirtualGateBook:
        """Obtem ou cria livro de gate virtual para o par politica/limiar."""
        key = (policy, threshold)
        if key not in self._gates:
            self._gates[key] = VirtualGateBook(threshold=threshold)
        return self._gates[key]

    def evaluate_boundary(self, event: ShadowBoundaryEvent) -> list[tuple[str, int, EvDecision]]:
        """Avalia cada politica e limiar de gate sobre o mesmo evento causal."""
        results: list[tuple[str, int, EvDecision]] = []
        for policy_name, probs in event.probabilities_by_policy.items():
            for threshold in self.virtual_gate_thresholds:
                gate = self._gate_for(policy_name, threshold)
                if not gate.allows():
                    decision = EvDecision(
                        action="ABSTAIN",
                        reason=f"gate_virtual({gate.consecutive_losses}<{threshold})",
                        ev_call=0.0,
                        ev_put=0.0,
                        selected_ev=0.0,
                        artifact_version=probs.artifact_version,
                    )
                else:
                    decision = decide_by_conservative_ev(
                        probs,
                        payout_call=event.payout_net_call,
                        payout_put=event.payout_net_put,
                        min_ev_margin=self.min_ev_margin,
                    )
                self.decisions.append((event.boundary_epoch, policy_name, threshold, decision))
                results.append((policy_name, threshold, decision))
        return results

    def evaluate_parallel_boundary(
        self,
        inp: ParallelBoundaryInput,
        *,
        max_quote_age_seconds: float = 2.0,
    ) -> list[ShadowPolicyRecord]:
        """Avalia abstencao, candidatos calibrados e Laya bruto na mesma fronteira."""
        precheck = common_precheck_reason(inp, max_quote_age_seconds)
        batch: list[ShadowPolicyRecord] = []
        for threshold in self.virtual_gate_thresholds:
            gate_abs = self._gate_for("abstain", threshold)
            batch.append(
                build_base_record(
                    inp,
                    policy="abstain",
                    threshold=threshold,
                    policy_kind="abstain",
                    min_ev_margin=self.min_ev_margin,
                    losses_before=gate_abs.consecutive_losses,
                    action="ABSTAIN",
                    reason="politica_abstencao",
                )
            )
            for policy_name, probs in inp.calibrated_by_policy.items():
                gate = self._gate_for(policy_name, threshold)
                if precheck is not None:
                    rec = build_base_record(
                        inp,
                        policy=policy_name,
                        threshold=threshold,
                        policy_kind="calibrated_ev",
                        min_ev_margin=self.min_ev_margin,
                        losses_before=gate.consecutive_losses,
                        action="ABSTAIN",
                        reason=precheck,
                        probs=probs,
                        artifact_version="" if probs is None else probs.artifact_version,
                    )
                elif probs is None:
                    rec = build_base_record(
                        inp,
                        policy=policy_name,
                        threshold=threshold,
                        policy_kind="calibrated_ev",
                        min_ev_margin=self.min_ev_margin,
                        losses_before=gate.consecutive_losses,
                        action="ABSTAIN",
                        reason=inp.artifact_errors.get(policy_name, "artefato_ausente"),
                    )
                elif not gate.allows():
                    rec = build_base_record(
                        inp,
                        policy=policy_name,
                        threshold=threshold,
                        policy_kind="calibrated_ev",
                        min_ev_margin=self.min_ev_margin,
                        losses_before=gate.consecutive_losses,
                        action="ABSTAIN",
                        reason=f"gate_virtual({gate.consecutive_losses}<{threshold})",
                        probs=probs,
                        artifact_version=probs.artifact_version,
                    )
                else:
                    dec = decide_by_conservative_ev(
                        probs,
                        payout_call=inp.payout_net_call,
                        payout_put=inp.payout_net_put,
                        min_ev_margin=self.min_ev_margin,
                    )
                    rec = build_base_record(
                        inp,
                        policy=policy_name,
                        threshold=threshold,
                        policy_kind="calibrated_ev",
                        min_ev_margin=self.min_ev_margin,
                        losses_before=gate.consecutive_losses,
                        action=dec.action,
                        reason=dec.reason,
                        probs=probs,
                        ev_call=dec.ev_call,
                        ev_put=dec.ev_put,
                        selected_ev=dec.selected_ev,
                        artifact_version=dec.artifact_version,
                    )
                batch.append(rec)

            gate_raw = self._gate_for("laya_raw", threshold)
            if precheck is not None:
                raw_action, raw_reason = "ABSTAIN", precheck
            elif not gate_raw.allows():
                raw_action = "ABSTAIN"
                raw_reason = f"gate_virtual({gate_raw.consecutive_losses}<{threshold})"
            else:
                raw_action = "CALL" if inp.raw_score_call >= inp.raw_score_put else "PUT"
                raw_reason = "referencia_laya_bruto"
            batch.append(
                build_base_record(
                    inp,
                    policy="laya_raw",
                    threshold=threshold,
                    policy_kind="reference_raw",
                    min_ev_margin=self.min_ev_margin,
                    losses_before=gate_raw.consecutive_losses,
                    action=raw_action,
                    reason=raw_reason,
                )
            )
        self.records.extend(batch)
        return batch

    def settle_virtual(self, policy_name: str, *, won: bool) -> None:
        """Propaga desfecho virtual para todos os limiares da politica."""
        for threshold in self.virtual_gate_thresholds:
            self._gate_for(policy_name, threshold).record_outcome(won=won)

    def settle_boundary(
        self,
        boundary_epoch: int,
        entry_tick: float | None,
        exit_tick: float | None,
    ) -> list[ShadowPolicyRecord]:
        """Liquida registros da fronteira pelo rotulo contratual real (empate perde)."""
        targets = [r for r in self.records if r.boundary_epoch == boundary_epoch]
        if not targets:
            return []
        if entry_tick is None or exit_tick is None or entry_tick <= 0.0 or exit_tick <= 0.0:
            for rec in targets:
                rec.label = None
                rec.virtual_pnl = None
                rec.gap_reason = rec.gap_reason or "extremos_ausentes"
            return targets
        label = contract_label_from_ticks(float(entry_tick), float(exit_tick))
        for rec in targets:
            rec.label = label
            gate = self._gate_for(rec.policy, rec.gate_threshold)
            if rec.action == "ABSTAIN":
                rec.virtual_pnl = 0.0
            else:
                won = rec.action == label
                rec.virtual_pnl = (
                    rec.payout_net_call if won and rec.action == "CALL" else (rec.payout_net_put if won else -1.0)
                )
                gate.record_outcome(won=won)
            rec.gate_losses_after = gate.consecutive_losses
        return targets

    def reconcile_official(
        self,
        boundary_epoch: int,
        *,
        contract_id: int,
        official_direction: str,
        official_win: bool | None,
        official_pnl: float | None,
    ) -> list[ShadowPolicyRecord]:
        """Correlaciona registros da fronteira com contrato oficial da conta demo."""
        targets = [r for r in self.records if r.boundary_epoch == boundary_epoch]
        for rec in targets:
            rec.official_contract_id = int(contract_id)
            rec.official_label = official_direction
            rec.official_pnl = official_pnl
            if official_win is None or rec.label is None or rec.action == "ABSTAIN":
                rec.official_agreement = None
            else:
                rec.official_agreement = (rec.action == rec.label) == official_win
        return targets

    def summary_counts(self) -> dict[str, dict[str, int]]:
        """Resume contagens de CALL, PUT e ABSTAIN por politica."""
        summary: dict[str, dict[str, int]] = {}
        for _, policy, _, decision in self.decisions:
            bucket = summary.setdefault(policy, {"CALL": 0, "PUT": 0, "ABSTAIN": 0})
            bucket[decision.action] += 1
        return summary
