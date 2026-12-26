"""Decisao contratual por EV conservador com abstencao como resultado valido."""

from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite, sqrt
from typing import Literal


DecisionAction = Literal["CALL", "PUT", "ABSTAIN"]


def wilson_lower_bound(wins: int, total: int, *, z: float = 1.96) -> float:
    """Calcula limite inferior de Wilson para taxa de acerto com suporte finito."""
    if total <= 0 or wins < 0 or wins > total or z <= 0.0:
        return 0.0
    p_hat = wins / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p_hat + z2 / (2.0 * total)
    margin = z * sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    return max(0.0, (center - margin) / denom)


def breakeven_probability(net_payout_rate: float) -> float:
    """Retorna probabilidade minima de equilibrio dado payout liquido b."""
    if not (isfinite(net_payout_rate) and net_payout_rate > 0.0):
        raise ValueError("net_payout_rate deve ser positivo e finito")
    return 1.0 / (1.0 + net_payout_rate)


def conservative_ev(prob_lower: float, net_payout_rate: float) -> float:
    """Calcula valor esperado conservador por unidade de stake."""
    if not (isfinite(prob_lower) and 0.0 <= prob_lower <= 1.0):
        raise ValueError("prob_lower deve estar no intervalo [0.0, 1.0]")
    if not (isfinite(net_payout_rate) and net_payout_rate > 0.0):
        raise ValueError("net_payout_rate deve ser positivo e finito")
    gross_payout = 1.0 + net_payout_rate
    return prob_lower * gross_payout - 1.0


@dataclass(frozen=True, slots=True)
class CalibratedProbabilities:
    """Distribuicao calibrada CALL/PUT/EMPATE com soma unitaria obrigatoria."""

    p_call: float
    p_put: float
    p_tie: float
    p_call_lower: float
    p_put_lower: float
    artifact_version: str

    def __post_init__(self) -> None:
        """Garante invariantes probabilisticas e versao de artefato."""
        probs = (self.p_call, self.p_put, self.p_tie, self.p_call_lower, self.p_put_lower)
        if not all(isfinite(p) and 0.0 <= p <= 1.0 for p in probs):
            raise ValueError("Probabilidades devem ser finitas e estar em [0.0, 1.0]")
        if not isclose(self.p_call + self.p_put + self.p_tie, 1.0, abs_tol=1e-6):
            raise ValueError("P(CALL) + P(PUT) + P(EMPATE) deve somar 1.0")
        if self.p_call_lower > self.p_call or self.p_put_lower > self.p_put:
            raise ValueError("Limite inferior nao pode superar a probabilidade pontual")
        if not self.artifact_version.strip():
            raise ValueError("artifact_version obrigatorio para decisao calibrada")


@dataclass(frozen=True, slots=True)
class EvDecision:
    """Saida auditavel da politica de decisao economica."""

    action: DecisionAction
    reason: str
    ev_call: float
    ev_put: float
    selected_ev: float
    artifact_version: str


def decide_by_conservative_ev(
    probs: CalibratedProbabilities,
    *,
    payout_call: float,
    payout_put: float,
    min_ev_margin: float = 0.0,
) -> EvDecision:
    """Seleciona CALL, PUT ou ABSTAIN exclusivamente pelo maior EV conservador."""
    if not (isfinite(min_ev_margin) and min_ev_margin >= 0.0):
        raise ValueError("min_ev_margin deve ser nao negativo e finito")
    ev_call = conservative_ev(probs.p_call_lower, payout_call)
    ev_put = conservative_ev(probs.p_put_lower, payout_put)
    if ev_call >= ev_put and ev_call > min_ev_margin:
        return EvDecision("CALL", "ev_conservador_positivo", ev_call, ev_put, ev_call, probs.artifact_version)
    if ev_put > ev_call and ev_put > min_ev_margin:
        return EvDecision("PUT", "ev_conservador_positivo", ev_call, ev_put, ev_put, probs.artifact_version)
    best = max(ev_call, ev_put)
    return EvDecision("ABSTAIN", "ev_insuficiente", ev_call, ev_put, best, probs.artifact_version)
