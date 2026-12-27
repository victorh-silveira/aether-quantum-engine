"""Entrada causal usada na observação contratual."""

from dataclasses import dataclass
from typing import Any

from src.domain.features.feature_vector import FeatureVector
from src.domain.models.market_data import Candle


@dataclass(frozen=True, slots=True)
class Signal:
    """Retrato causal sem referências mutáveis ao estado operacional."""

    epoch: int
    cycle: int
    candles: tuple[Candle, ...]
    indicators: FeatureVector | tuple[tuple[str, float], ...]
    scores: tuple[float, float]
    direction: str
    signature: str
    balance: float
    deadline: float
    reference_veto: str | None = None
    demo_losses: int | None = None
    demo_sizing: tuple[float, float, bool] | None = None
    trace_id: str = ""


def _error_detail(exc: BaseException) -> str:
    """Formata tipo e mensagem curta do erro sem quebras de linha."""
    name = type(exc).__name__
    message = " ".join(str(exc).split())
    return f"{name}: {message[:120]}" if message else name


def _virtual_start(quote: dict[str, float], boundary: int, now: float) -> int:
    """Aceita o início da corretora um segundo à frente sem sair da janela M1."""
    local = int(now)
    broker = int(quote["start"])
    start = max(local, broker)
    if not (
        broker <= local + 1
        and boundary <= quote["spot_time"] <= broker <= start <= quote["spot_time"] + 2
        and start < boundary + 15
    ):
        raise ValueError("Proposta defasada")
    return start


def build_signal(
    orch: Any,
    candles: list[Candle],
    indicators: FeatureVector | dict[str, float],
    decision: Any,
    *,
    epoch: int,
    deadline: float,
    reference_veto: str | None,
    sizing: tuple[float, float, bool] | None,
    trace_id: str,
) -> Signal:
    """Empacota entrada causal imutavel para o observador contratual."""
    ind: FeatureVector | tuple[tuple[str, float], ...] = (
        indicators if isinstance(indicators, FeatureVector) else tuple(indicators.items())
    )
    vloss = getattr(vars(orch).get("_virtual_loss_state"), "losses", 0)
    return Signal(
        epoch,
        orch._active_cycle_id,
        tuple(candles),
        ind,
        (decision.prob_call, decision.prob_put),
        decision.direction.name,
        decision.signal_signature,
        float(orch.state.balance),
        deadline,
        reference_veto,
        vloss,
        sizing,
        trace_id,
    )
