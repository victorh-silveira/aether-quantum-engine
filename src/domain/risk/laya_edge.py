"""Vantagem econômica por unidade de stake em um contrato binário."""

import math


def validate_min_edge(min_edge: float) -> None:
    """Rejeita limites que permitam expectativa negativa ou não finita."""
    if not math.isfinite(min_edge) or min_edge < 0.0:
        raise ValueError("min_edge deve ser finito e não negativo")


def has_positive_edge(probability: float, payout_rate: float, min_edge: float = 0.0) -> bool:
    """Exige vantagem superior ao limite, inclusive no ponto de equilíbrio."""
    validate_min_edge(min_edge)
    return (
        math.isfinite(payout_rate)
        and payout_rate > 0.0
        and 0.0 <= probability <= 1.0
        and probability > (1.0 + min_edge) / (1.0 + payout_rate)
    )
