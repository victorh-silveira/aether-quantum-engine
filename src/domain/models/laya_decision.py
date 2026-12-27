"""Modelo de dominio para decisao binaria continua produzida pelo Laya."""

from __future__ import annotations

from dataclasses import dataclass, replace

from src.domain.features.feature_vector import FEATURE_VERSION
from src.domain.models.trade import TradeDirection


@dataclass(frozen=True, slots=True)
class LayaDecision:
    """Decisão binária com escores do Laya, antes da calibração contratual."""

    symbol: str
    direction: TradeDirection
    probability: float
    prob_call: float
    prob_put: float
    confidence: float
    latency_ms: float
    indicators: dict[str, float]
    model_version: str = "convaiinnovations/laya"
    signal_signature: str = ""
    feature_version: str = FEATURE_VERSION
    rubric_version: str = ""
    feature_hash: str = ""
    rubric_hash: str = ""

    def __post_init__(self) -> None:
        """Valida que a direcao e estritamente binaria (CALL ou PUT)."""
        if self.direction not in (TradeDirection.CALL, TradeDirection.PUT):
            raise ValueError(f"LayaDecision exige CALL ou PUT continuo, recebido {self.direction!r}")

    def inverted(self) -> LayaDecision:
        """Remapeia os rótulos para o experimento com o lado oposto."""
        direction = TradeDirection.PUT if self.direction is TradeDirection.CALL else TradeDirection.CALL
        return replace(self, direction=direction, prob_call=self.prob_put, prob_put=self.prob_call)

    @property
    def margin_pp(self) -> float:
        """Mede a distância entre as probabilidades em pontos percentuais."""
        return 100.0 * abs(self.prob_call - self.prob_put)

    def with_minority_margin(self, threshold_pp: float) -> LayaDecision:
        """Escolhe o lado minoritário a partir da margem e mantém sua probabilidade original."""
        margin_pp = self.margin_pp
        if threshold_pp <= 0 or margin_pp + 1e-10 < threshold_pp:
            return self
        return self.minority()

    def minority(self) -> LayaDecision:
        """Escolhe o lado minoritário e preserva o desempate em probabilidades iguais."""
        if self.prob_call == self.prob_put:
            return self
        if self.prob_call < self.prob_put:
            return replace(self, direction=TradeDirection.CALL, probability=self.prob_call)
        return replace(self, direction=TradeDirection.PUT, probability=self.prob_put)
