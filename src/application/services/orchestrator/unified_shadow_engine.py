"""Motor unificado de sombra para comparacao pareada de politicas na mesma fronteira."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from src.domain.decision.ev_policy import CalibratedProbabilities, EvDecision, decide_by_conservative_ev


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

    min_ev_margin: float = 0.0
    virtual_gate_thresholds: tuple[int, ...] = (0, 1, 2, 3)
    decisions: list[tuple[int, str, int, EvDecision]] = field(default_factory=list)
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

    def settle_virtual(self, policy_name: str, *, won: bool) -> None:
        """Propaga desfecho virtual para todos os limiares da politica."""
        for threshold in self.virtual_gate_thresholds:
            self._gate_for(policy_name, threshold).record_outcome(won=won)

    def summary_counts(self) -> dict[str, dict[str, int]]:
        """Resume contagens de CALL, PUT e ABSTAIN por politica."""
        summary: dict[str, dict[str, int]] = {}
        for _, policy, _, decision in self.decisions:
            bucket = summary.setdefault(policy, {"CALL": 0, "PUT": 0, "ABSTAIN": 0})
            bucket[decision.action] += 1
        return summary
