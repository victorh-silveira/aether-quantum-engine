"""Verifica os limites da probabilidade enviada na proposta."""

import pytest

from src.infrastructure.handlers.trade_handler_quote_guard import validate_quote_guard_params
from src.infrastructure.handlers.trade_handler_requests import require_current_signal_candle


@pytest.mark.parametrize("probability", [0.0, 1.0, None])
def test_probabilidade_opcional(probability: float | None) -> None:
    """Aceita extremos válidos e ausência quando a política permite."""
    validate_quote_guard_params({"_quote_guard_side_probability": probability}, {})


@pytest.mark.parametrize("probability", [None, "inválida", float("nan"), 1.01])
def test_probabilidade_obrigatoria(probability: object) -> None:
    """Recusa ausência, valor ilegível, não finito ou fora do intervalo."""
    with pytest.raises(RuntimeError, match="sem probabilidade"):
        validate_quote_guard_params({"_quote_guard_side_probability": probability}, {"require_quote_edge": True})


def test_piloto_identificado() -> None:
    """Preserva a política própria do piloto de indicador reconhecido."""
    validate_quote_guard_params(
        {"_indicator_demo_pilot": True, "_indicator_model_version": "pullback-1-demo"}, {"require_quote_edge": True}
    )


def test_periodo_desconhecido() -> None:
    """Veta período desconhecido antes da checagem do relógio."""
    with pytest.raises(RuntimeError, match="Periodo"):
        require_current_signal_candle({"_signal_candle_epoch": 60, "_indicator_period_seconds": 17})
