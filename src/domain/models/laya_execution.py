"""Modo de operação e janela de entrada dos sinais do Laya."""

from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal, cast

from src.domain.risk.laya_edge import validate_min_edge


LayaExecutionMode = Literal["shadow", "demo_probe", "kelly"]
M5_SECONDS = 300


def laya_execution_mode(config: dict[str, Any]) -> LayaExecutionMode:
    """Resolve o modo explícito, com sombra como padrão."""
    value = config.get("laya", {}).get("execution_mode", "shadow")
    if value not in ("shadow", "demo_probe", "kelly"):
        raise ValueError("laya.execution_mode inválido")
    return cast(LayaExecutionMode, value)


def laya_entry_window_seconds(config: dict[str, Any]) -> float:
    """Resolve o prazo de operação, independente dos filtros técnicos."""
    seconds = float(config.get("laya", {}).get("entry_window_seconds", 15))
    if not isfinite(seconds) or not 0.0 < seconds <= 15.0:
        raise ValueError("laya.entry_window_seconds deve estar no intervalo (0, 15]")
    return seconds


def laya_cycle_granularity(config: dict[str, Any]) -> int:
    """Resolve granularidade do ciclo operacional em segundos (padrao 300s)."""
    return max(60, int(config.get("data_handler", {}).get("micro_granularity", M5_SECONDS) or M5_SECONDS))


def laya_contract_duration_seconds(config: dict[str, Any]) -> int:
    """Resolve em segundos a duração Rise/Fall em minutos do SSOT."""
    params = config.get("risk_management", {}).get("params", {})
    duration = params.get("duration", laya_cycle_granularity(config) // 60)
    if type(duration) is not int or duration <= 0 or params.get("duration_unit", "m") != "m":
        raise ValueError("A duração do contrato Laya deve ser inteira e em minutos")
    return duration * 60


def validate_laya_execution_settings(config: dict[str, Any]) -> None:
    """Valida modo, prazo e as restrições de risco na inicialização."""
    laya_execution_mode(config)
    laya_entry_window_seconds(config)
    risk = config.get("risk_management", {})
    granularity = laya_cycle_granularity(config)
    timing = config.get("orchestrator", {})
    legacy_timing = config.get("orchestrator_timing_config", {})
    pullback = config.get("pullback_strategy", {})
    data = config.get("data_handler", {})
    if "micro_granularity" in data and (
        data["micro_granularity"] != 60
        or data.get("mini_granularity", 60) != 60
        or laya_entry_window_seconds(config) != 15
        or laya_contract_duration_seconds(config) != granularity
        or any(
            timing.get(key, granularity) != granularity
            for key in ("signature_boundary_seconds", "cycle_interval_seconds")
        )
        or legacy_timing.get("signature_boundary_seconds", granularity) != granularity
        or (pullback.get("enabled") and pullback.get("period_seconds", granularity) != granularity)
    ):
        raise ValueError("Ciclo, fronteira e duração do perfil Laya M1 devem coincidir")
    validate_min_edge(float(risk.get("kelly", {}).get("min_edge", 0.0)))
    if risk.get("paroli", {}).get("enabled", False):
        raise ValueError("Paroli deve estar desligado na política operacional Laya")


@dataclass(frozen=True, slots=True)
class LayaEntryWindow:
    """Identifica uma vela e a janela em que seu sinal pode ser enviado."""

    candle_epoch: int
    seconds: float
    granularity: int = M5_SECONDS

    @property
    def closed_at(self) -> int:
        """Retorna a fronteira que fechou a vela do sinal."""
        return self.candle_epoch + self.granularity

    def remaining(self, now: float) -> float:
        """Retorna o orçamento restante, com zero fora da janela."""
        age = now - self.closed_at
        return self.seconds - age if 0 <= age < self.seconds else 0.0
