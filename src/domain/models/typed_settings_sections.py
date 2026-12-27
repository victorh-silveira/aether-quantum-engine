"""Secoes tipadas e validadores estritos para o SSOT config/settings.json."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


_EMBEDDED_CREDENTIAL_RE = re.compile(r"://[^:/@\s]+:[^/@\s]+@")

ALLOWED_SECTION_KEYS: dict[str, frozenset[str]] = {
    "trading": frozenset({"mode"}),
    "data_handler": frozenset(
        {
            "buffer_limit",
            "fetch_count",
            "granularity",
            "history_bars",
            "micro_granularity",
            "micro_history_bars",
            "micro_fetch_count",
            "min_required_points",
            "mini_granularity",
            "mini_history_bars",
            "mini_fetch_count",
        }
    ),
    "infra": frozenset({"enabled", "fail_fast", "minio", "redis", "timescale"}),
    "telemetry": frozenset({"host", "port", "otlp_endpoint"}),
    "laya.unified_shadow": frozenset(
        {
            "enabled",
            "min_ev_margin",
            "max_quote_age_seconds",
            "virtual_gate_thresholds",
            "schema_version",
            "feature_version",
            "baseline_artifact_dir",
            "model_artifact_dir",
            "store_path",
            "enforce_artifact_for_demo",
        }
    ),
}


def _validate_section_keys(raw: dict[str, Any]) -> None:
    """Rejeita chaves desconhecidas dentro das secoes aninhadas em modo estrito."""
    section_map: dict[str, Any] = {
        "trading": raw.get("trading"),
        "data_handler": raw.get("data_handler"),
        "infra": raw.get("infra"),
        "telemetry": raw.get("telemetry"),
        "laya.unified_shadow": (raw.get("laya") or {}).get("unified_shadow"),
    }
    for name, allowed in ALLOWED_SECTION_KEYS.items():
        sec = section_map.get(name)
        if isinstance(sec, dict):
            unknown = set(sec) - allowed
            if unknown:
                raise ValueError(f"Chaves desconhecidas em {name}: {sorted(unknown)}")


@dataclass(frozen=True, slots=True)
class LayaSettings:
    """Parametros principais do motor Laya System 1."""

    engine: str = "laya"
    model_id: str = "convaiinnovations/laya"
    model_revision: str = ""
    device: str = "auto"
    context_candles: int = 6


@dataclass(frozen=True, slots=True)
class ShadowSettings:
    """Parametros da sombra unificada e limites economicos."""

    enabled: bool = True
    min_ev_margin: float = 0.02
    max_quote_age_seconds: float = 2.0
    virtual_gate_thresholds: tuple[int, ...] = (0, 1, 2, 3)
    schema_version: str = "ds-m1-v1"
    store_path: str = "artifacts/unified_shadow/records.jsonl"


@dataclass(frozen=True, slots=True)
class FeatureSettings:
    """Parametros de janela e versao do FeatureVector."""

    feature_version: str = "fv-m1-v1"
    bars_window: int = 250


@dataclass(frozen=True, slots=True)
class RubricSettings:
    """Parametros da rubrica contratual versionada."""

    protocol: str = "contract-m1-v1"
    training_days: int = 28
    days: int = 28
    gap_days: int = 1


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """Caminhos de artefatos calibrados para sombra e operacao."""

    baseline_artifact_dir: str = ""
    model_artifact_dir: str = ""
    enforce_artifact_for_demo: bool = False


@dataclass(frozen=True, slots=True)
class InfraSettings:
    """Configuracao de Redis, TimescaleDB e MinIO opcional."""

    enabled: bool = True
    fail_fast: bool = False
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_key_prefix: str = "aether"
    timescale_capture_enabled: bool = True
    timescale_dsn: str = ""
    minio_enabled: bool = False
    minio_endpoint: str = "localhost:9000"
    minio_bucket: str = "dl-models"


@dataclass(frozen=True, slots=True)
class TelemetrySettings:
    """Parametros de metricas Prometheus e exportacao OTLP opcional."""

    host: str = "127.0.0.1"
    port: int = 9100
    otlp_endpoint: str = ""


@dataclass(frozen=True, slots=True)
class KillSwitchSettings:
    """Freios de risco e kill-switch persistido."""

    enabled: bool = True
    stop_loss_pct: float = 0.02
    max_drawdown_pct: float = 0.03
    max_trades_per_session: int = 40
    max_consecutive_losses: int = 3
    cooldown_seconds: float = 300.0
    kill_switch_active: bool = False


@dataclass(frozen=True, slots=True)
class ResearchSettings:
    """Parametros de pesquisa offline, replicas e semente deterministica."""

    replicas: int = 2000
    seed: int = 1729
    min_frequency: float = 0.9
    min_coverage: float = 0.9


def parse_sections(
    raw: dict[str, Any],
    *,
    strict: bool = False,
    reject_embedded_secrets: bool = False,
) -> dict[str, Any]:
    """Valida e converte todas as secoes estendidas do SSOT."""
    if strict:
        _validate_section_keys(raw)
    laya_cfg = raw.get("laya", {})
    us_cfg = laya_cfg.get("unified_shadow", {})
    cs_cfg = laya_cfg.get("contract_shadow", {})
    ind_cfg = laya_cfg.get("indicators", {})
    infra_cfg = raw.get("infra", {})
    redis_cfg = infra_cfg.get("redis", {})
    ts_cfg = infra_cfg.get("timescale", {})
    minio_cfg = infra_cfg.get("minio", {})
    tel_cfg = raw.get("telemetry", {})
    brakes_cfg = raw.get("risk_management", {}).get("brakes", {})
    res_cfg = raw.get("research", {})

    redis_url = str(redis_cfg.get("url", "redis://127.0.0.1:6379/0"))
    ts_dsn = str(ts_cfg.get("dsn", ""))
    if reject_embedded_secrets:
        if _EMBEDDED_CREDENTIAL_RE.search(ts_dsn):
            raise ValueError("Segredo embutido proibido em infra.timescale.dsn")
        if _EMBEDDED_CREDENTIAL_RE.search(redis_url):
            raise ValueError("Segredo embutido proibido em infra.redis.url")

    bars_window = int(ind_cfg.get("bars_window", 250))
    if bars_window < 51:
        raise ValueError("laya.indicators.bars_window deve ser >= 51")
    min_ev = float(us_cfg.get("min_ev_margin", 0.02))
    if min_ev < 0.0:
        raise ValueError("laya.unified_shadow.min_ev_margin nao pode ser negativo")
    max_quote_age = float(us_cfg.get("max_quote_age_seconds", 2.0))
    if max_quote_age <= 0.0:
        raise ValueError("laya.unified_shadow.max_quote_age_seconds deve ser positivo")
    tel_port = int(tel_cfg.get("port", 9100))
    if not (1 <= tel_port <= 65535):
        raise ValueError("telemetry.port deve estar entre 1 e 65535")

    return {
        "laya": LayaSettings(
            engine=str(laya_cfg.get("engine", "laya")),
            model_id=str(laya_cfg.get("model_id", "convaiinnovations/laya")),
            model_revision=str(laya_cfg.get("model_revision", "")),
            device=str(laya_cfg.get("device", "auto")),
            context_candles=int(laya_cfg.get("context_candles", 6)),
        ),
        "shadow": ShadowSettings(
            enabled=bool(us_cfg.get("enabled", True)),
            min_ev_margin=min_ev,
            max_quote_age_seconds=max_quote_age,
            virtual_gate_thresholds=tuple(int(g) for g in us_cfg.get("virtual_gate_thresholds", (0, 1, 2, 3))),
            schema_version=str(us_cfg.get("schema_version", "ds-m1-v1")),
            store_path=str(us_cfg.get("store_path", "artifacts/unified_shadow/records.jsonl")),
        ),
        "features": FeatureSettings(
            feature_version=str(us_cfg.get("feature_version", "fv-m1-v1")),
            bars_window=bars_window,
        ),
        "rubric": RubricSettings(
            protocol=str(cs_cfg.get("protocol", "contract-m1-v1")),
            training_days=int(cs_cfg.get("training_days", 28)),
            days=int(cs_cfg.get("days", 28)),
            gap_days=int(cs_cfg.get("gap_days", 1)),
        ),
        "model": ModelSettings(
            baseline_artifact_dir=str(us_cfg.get("baseline_artifact_dir", "")),
            model_artifact_dir=str(us_cfg.get("model_artifact_dir", "")),
            enforce_artifact_for_demo=bool(us_cfg.get("enforce_artifact_for_demo", False)),
        ),
        "infra": InfraSettings(
            enabled=bool(infra_cfg.get("enabled", True)),
            fail_fast=bool(infra_cfg.get("fail_fast", False)),
            redis_url=redis_url,
            redis_key_prefix=str(redis_cfg.get("key_prefix", "aether")),
            timescale_capture_enabled=bool(ts_cfg.get("capture_enabled", True)),
            timescale_dsn=ts_dsn,
            minio_enabled=bool(minio_cfg.get("enabled", False)),
            minio_endpoint=str(minio_cfg.get("endpoint", "localhost:9000")),
            minio_bucket=str(minio_cfg.get("bucket", "dl-models")),
        ),
        "telemetry": TelemetrySettings(
            host=str(tel_cfg.get("host", "127.0.0.1")),
            port=tel_port,
            otlp_endpoint=str(tel_cfg.get("otlp_endpoint", "")),
        ),
        "kill_switch": KillSwitchSettings(
            enabled=bool(brakes_cfg.get("enabled", True)),
            stop_loss_pct=float(brakes_cfg.get("stop_loss_pct", 0.02)),
            max_drawdown_pct=float(brakes_cfg.get("max_drawdown_pct", 0.03)),
            max_trades_per_session=int(brakes_cfg.get("max_trades_per_session", 40)),
            max_consecutive_losses=int(brakes_cfg.get("max_consecutive_losses", 3)),
            cooldown_seconds=float(brakes_cfg.get("cooldown_seconds", 300.0)),
            kill_switch_active=bool(brakes_cfg.get("kill_switch_active", False)),
        ),
        "research": ResearchSettings(
            replicas=int(res_cfg.get("replicas", cs_cfg.get("replicas", 2000))),
            seed=int(res_cfg.get("seed", cs_cfg.get("seed", 1729))),
            min_frequency=float(res_cfg.get("min_frequency", cs_cfg.get("min_frequency", 0.9))),
            min_coverage=float(res_cfg.get("min_coverage", cs_cfg.get("min_coverage", 0.9))),
        ),
    }
