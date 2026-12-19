"""Identidade temporal dos artefatos formais de pesquisa Laya."""

from typing import Any


def study_profile(document: dict[str, Any]) -> tuple[int, int]:
    """Resolve período do sinal e duração contratual do protocolo informado."""
    protocol = document.get("protocol")
    if protocol == 2:
        period = document.get("signal_period_seconds")
        duration = document.get("duration_seconds")
        if type(period) is int and type(duration) is int and period == duration == 60:
            return period, duration
    raise ValueError("Protocolo ou horizonte do estudo Laya inválido")
