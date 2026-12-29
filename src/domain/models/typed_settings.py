"""Configuracao tipada e imutavel por secao com validacao estrita e hash SHA-256."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

from src.domain.models.typed_settings_sections import (
    FeatureSettings,
    InfraSettings,
    KillSwitchSettings,
    LayaSettings,
    ModelSettings,
    ResearchSettings,
    RubricSettings,
    ShadowSettings,
    TelemetrySettings,
    parse_sections,
)


ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "anchor",
        "symbols",
        "trading",
        "laya",
        "api_config",
        "data_handler",
        "infra",
        "logging",
        "orchestrator",
        "orchestrator_timing_config",
        "risk_management",
        "telemetry",
        "research",
    }
)


@dataclass(frozen=True, slots=True)
class MarketSettings:
    """Parametros de ativo e janela temporal da estrategia."""

    anchor: str
    symbols: tuple[str, ...]
    mode: str
    granularity_seconds: int


@dataclass(frozen=True, slots=True)
class RiskPolicySettings:
    """Limites imutaveis de risco, stake e stop win."""

    contract_type: str
    duration_minutes: int
    stake_min: float
    min_stake_pct: float
    max_stake_pct: float
    stop_win_pct: float
    recovery_enabled: bool


@dataclass(frozen=True, slots=True)
class ExecutionPolicySettings:
    """Restricoes de entrada, derrapagem e execucao."""

    execution_mode: str
    entry_window_seconds: float
    max_adverse_spot_slippage_atr: float


@dataclass(frozen=True, slots=True)
class TypedSettings:
    """Visao imutavel e tipada do SSOT config/settings.json."""

    market: MarketSettings
    risk: RiskPolicySettings
    execution: ExecutionPolicySettings
    config_hash: str
    laya: LayaSettings = field(default_factory=LayaSettings)
    shadow: ShadowSettings = field(default_factory=ShadowSettings)
    features: FeatureSettings = field(default_factory=FeatureSettings)
    rubric: RubricSettings = field(default_factory=RubricSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    infra: InfraSettings = field(default_factory=InfraSettings)
    telemetry: TelemetrySettings = field(default_factory=TelemetrySettings)
    kill_switch: KillSwitchSettings = field(default_factory=KillSwitchSettings)
    research: ResearchSettings = field(default_factory=ResearchSettings)


def compute_config_hash(raw: dict[str, Any]) -> str:
    """Calcula hash SHA-256 canonico de um dicionario de configuracao."""
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def parse_typed_settings(
    raw: dict[str, Any],
    *,
    strict: bool = False,
    reject_embedded_secrets: bool = False,
) -> TypedSettings:
    """Converte e valida o dicionario SSOT em modelos imutaveis tipados."""
    if strict:
        unknown = set(raw) - ALLOWED_TOP_LEVEL_KEYS
        if unknown:
            raise ValueError(f"Chaves desconhecidas em settings: {sorted(unknown)}")
    anchor = str(raw.get("anchor", "")).strip()
    if not anchor:
        raise ValueError("anchor obrigatorio em settings")
    raw_symbols = raw.get("symbols") or [anchor]
    symbols = tuple(dict.fromkeys(str(s).strip() for s in raw_symbols if str(s).strip()))
    if anchor not in symbols:
        raise ValueError("anchor deve estar presente em symbols")
    mode = str(raw.get("trading", {}).get("mode", "demo")).strip().lower()
    if mode not in ("demo", "real"):
        raise ValueError("trading.mode invalido")
    granularity = int(raw.get("data_handler", {}).get("micro_granularity", 60))
    if granularity <= 0:
        raise ValueError("data_handler.micro_granularity deve ser positivo")

    risk_cfg = raw.get("risk_management", {})
    params = risk_cfg.get("params", {})
    max_stake_pct = float(params.get("max_stake_pct", 0.05))
    min_stake_pct = float(params.get("min_stake_pct", 0.005))
    if not (0.0 < min_stake_pct <= max_stake_pct <= 0.05):
        raise ValueError("Limites min_stake_pct/max_stake_pct violam teto global de 5%")
    duration_minutes = int(params.get("duration", 1))
    if duration_minutes <= 0:
        raise ValueError("risk_management.params.duration deve ser positivo")
    stake_min = float(params.get("stake_min", 1.0))
    if stake_min <= 0.0:
        raise ValueError("risk_management.params.stake_min deve ser positivo")
    stop_win_pct = float(params.get("stop_win_pct", 0.02))
    if stop_win_pct < 0.0:
        raise ValueError("risk_management.params.stop_win_pct nao pode ser negativo")

    laya_cfg = raw.get("laya", {})
    exec_mode = str(laya_cfg.get("execution_mode", "shadow"))
    if exec_mode not in ("shadow", "demo_probe", "kelly"):
        raise ValueError("laya.execution_mode invalido")
    entry_window = float(laya_cfg.get("entry_window_seconds", 15.0))
    if not (0.0 < entry_window <= 15.0):
        raise ValueError("laya.entry_window_seconds deve estar em (0, 15]")
    max_slip = float(raw.get("orchestrator", {}).get("execution", {}).get("max_adverse_spot_slippage_atr", 0.15))
    if max_slip < 0.0:
        raise ValueError("max_adverse_spot_slippage_atr nao pode ser negativo")

    raw_contract_type = str(params.get("contract_type", "CALL")).strip().upper() or "CALL"
    if raw_contract_type not in ("CALL", "PUT", "RISE_FALL"):
        raise ValueError(f"contract_type invalido para RISE/FALL: {raw_contract_type}")
    sections = parse_sections(raw, strict=strict, reject_embedded_secrets=reject_embedded_secrets)
    return TypedSettings(
        market=MarketSettings(anchor=anchor, symbols=symbols, mode=mode, granularity_seconds=granularity),
        risk=RiskPolicySettings(
            contract_type=raw_contract_type,
            duration_minutes=duration_minutes,
            stake_min=stake_min,
            min_stake_pct=min_stake_pct,
            max_stake_pct=max_stake_pct,
            stop_win_pct=stop_win_pct,
            recovery_enabled=bool(risk_cfg.get("recovery", {}).get("enabled", False)),
        ),
        execution=ExecutionPolicySettings(
            execution_mode=exec_mode,
            entry_window_seconds=entry_window,
            max_adverse_spot_slippage_atr=max_slip,
        ),
        config_hash=compute_config_hash(raw),
        **sections,
    )
