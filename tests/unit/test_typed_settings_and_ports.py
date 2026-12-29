"""Testes de infra opcional, settings tipados estritos, composition root e portas."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock

import pytest
import yaml

from src.application.composition_root import (
    SystemClockAdapter,
    compose_runtime_adapters,
)
from src.application.ports.outbound import ClockPort, KillSwitchPort
from src.application.services.orchestrator.engine_session import load_typed_engine_config
from src.domain.models.typed_settings import parse_typed_settings
from src.infrastructure.factories.infra_factory import (
    create_infra_services,
    resolve_timescale_dsn,
    validate_infra_services,
)
from src.infrastructure.storage.local_model_store import LocalModelStore
from src.infrastructure.storage.minio_model_store import MinioModelStore
from src.shared.paths import repo_path


def _base_valid_raw() -> dict[str, Any]:
    """Carrega settings.json canonico para mutacoes controladas em teste."""
    return json.loads(repo_path("config", "settings.json").read_text(encoding="utf-8"))


def test_real_settings_json_passes_strict_and_secret_checks() -> None:
    """Valida que config/settings.json real passa modo estrito sem segredos embutidos."""
    raw = _base_valid_raw()
    typed = parse_typed_settings(raw, strict=True, reject_embedded_secrets=True)
    assert typed.market.anchor == raw["anchor"]
    assert typed.infra.minio_enabled is False
    assert typed.infra.timescale_dsn == ""
    assert typed.telemetry.otlp_endpoint == ""
    assert typed.shadow.min_ev_margin == pytest.approx(0.02)

    cfg, ts, logger = load_typed_engine_config()
    assert cfg["anchor"] == raw["anchor"]
    assert ts is not None and ts.config_hash == typed.config_hash
    assert logger.name == "AETH"


def test_strict_settings_rejects_unknown_keys_invalid_values_and_secrets() -> None:
    """Configuracao invalida falha antes de conexao ou compra."""
    with pytest.raises(ValueError, match="Chaves desconhecidas"):
        parse_typed_settings({**_base_valid_raw(), "chave_desconhecida": 1}, strict=True)

    bad_dsn = _base_valid_raw()
    bad_dsn["infra"]["timescale"]["dsn"] = "postgresql://user:secret@localhost:5432/aether"
    with pytest.raises(ValueError, match="Segredo embutido"):
        parse_typed_settings(bad_dsn, strict=True, reject_embedded_secrets=True)

    bad_redis = _base_valid_raw()
    bad_redis["infra"]["redis"]["url"] = "redis://user:secret@127.0.0.1:6379/0"
    with pytest.raises(ValueError, match="Segredo embutido"):
        parse_typed_settings(bad_redis, strict=True, reject_embedded_secrets=True)

    bad_bars = _base_valid_raw()
    bad_bars["laya"]["indicators"]["bars_window"] = 20
    with pytest.raises(ValueError, match="bars_window"):
        parse_typed_settings(bad_bars, strict=True)

    bad_ev = _base_valid_raw()
    bad_ev["laya"]["unified_shadow"]["min_ev_margin"] = -0.1
    with pytest.raises(ValueError, match="min_ev_margin"):
        parse_typed_settings(bad_ev, strict=True)

    bad_age = _base_valid_raw()
    bad_age["laya"]["unified_shadow"]["max_quote_age_seconds"] = 0.0
    with pytest.raises(ValueError, match="max_quote_age_seconds"):
        parse_typed_settings(bad_age, strict=True)

    bad_port = _base_valid_raw()
    bad_port["telemetry"]["port"] = 70000
    with pytest.raises(ValueError, match="telemetry.port"):
        parse_typed_settings(bad_port, strict=True)


@pytest.mark.asyncio
async def test_infra_without_minio_and_with_optional_minio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inicializa sem MinIO por padrao e valida MinIO apenas quando habilitado."""
    services_default = create_infra_services({"infra": {"enabled": True, "fail_fast": True}})
    assert isinstance(services_default.model_store, LocalModelStore)
    services_default.state_store.ping = AsyncMock(return_value=True)
    services_default.market_writer.ping = AsyncMock(return_value=True)
    await validate_infra_services(services_default, {"infra": {"enabled": True, "fail_fast": True}})

    services_minio = create_infra_services({"infra": {"enabled": True, "fail_fast": True, "minio": {"enabled": True}}})
    assert isinstance(services_minio.model_store, MinioModelStore)
    services_minio.state_store.ping = AsyncMock(return_value=True)
    services_minio.market_writer.ping = AsyncMock(return_value=True)
    services_minio.model_store.head = AsyncMock(return_value=True)
    await validate_infra_services(services_minio, {"infra": {"enabled": True, "fail_fast": True}})

    monkeypatch.delenv("AETHER_PG_DSN", raising=False)
    monkeypatch.delenv("AETHER_PG_PASSWORD", raising=False)
    assert resolve_timescale_dsn({}) == "postgresql://localhost:5432/aether"

    monkeypatch.setenv("AETHER_PG_PASSWORD", "pw")
    assert resolve_timescale_dsn({}) == "postgresql://aether:pw@localhost:5432/aether"

    monkeypatch.setenv("AETHER_PG_DSN", "postgresql://custom/db")
    assert resolve_timescale_dsn({}) == "postgresql://custom/db"


def test_composition_root_clock_and_kill_switch_ports() -> None:
    """Valida compose_runtime_adapters, SystemClockAdapter e KillSwitchPort."""
    typed = parse_typed_settings(_base_valid_raw(), strict=True, reject_embedded_secrets=True)
    clock = SystemClockAdapter()
    assert isinstance(clock, ClockPort)
    assert clock.now_epoch() > 0.0

    class _DummyKillSwitch:
        async def is_active(self) -> bool:
            return False

        async def reason(self) -> str:
            return "ok"

    ks = _DummyKillSwitch()
    assert isinstance(ks, KillSwitchPort)
    comp = compose_runtime_adapters(typed, clock=clock, kill_switch=ks)
    assert comp.settings.config_hash == typed.config_hash
    assert comp.kill_switch is ks

    with pytest.raises(TypeError, match="ClockPort"):
        compose_runtime_adapters(typed, clock="invalid")  # type: ignore[arg-type]


def test_docker_compose_minio_and_tempo_are_optional_profiles() -> None:
    """Garante que MinIO e Tempo estao em profiles opcionais e Grafana nao depende do Tempo."""
    compose = yaml.safe_load(repo_path("infra", "docker", "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert services["aether-core-storage-minio"]["profiles"] == ["storage"]
    assert services["aether-observe-traces-tempo"]["profiles"] == ["traces"]
    grafana_deps = services["aether-observe-dashboards-grafana"]["depends_on"]
    assert "aether-observe-traces-tempo" not in grafana_deps


def test_real_settings_json_strict_and_nested_unknown_keys_rejected() -> None:
    """Valida config/settings.json real em modo estrito e rejeita chaves desconhecidas aninhadas."""
    real_raw = json.loads(repo_path("config", "settings.json").read_text(encoding="utf-8"))
    typed = parse_typed_settings(real_raw, strict=True, reject_embedded_secrets=True)
    assert typed.market.anchor == real_raw["anchor"]
    assert typed.shadow.schema_version == "dataset-m1-v2"
    assert parse_typed_settings({"anchor": "R_10"}, strict=True).market.anchor == "R_10"

    for section in ("trading", "data_handler", "infra", "telemetry"):
        bad = json.loads(json.dumps(real_raw))
        bad[section]["unknown_nested_key"] = 1
        with pytest.raises(ValueError, match=f"Chaves desconhecidas em {section}"):
            parse_typed_settings(bad, strict=True)

    bad_shadow = json.loads(json.dumps(real_raw))
    bad_shadow["laya"]["unified_shadow"]["unknown_shadow_key"] = 1
    with pytest.raises(ValueError, match="Chaves desconhecidas em laya.unified_shadow"):
        parse_typed_settings(bad_shadow, strict=True)


@pytest.mark.asyncio
async def test_run_main_injects_runtime_composition_into_orchestrator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Garante que run.main injeta runtime_composition, typed_settings e config_hash no Orchestrator."""
    from types import SimpleNamespace

    import run as run_mod

    real_raw = json.loads(repo_path("config", "settings.json").read_text(encoding="utf-8"))
    created: list[Any] = []

    class _FakeOrchestrator:
        def __init__(self, cfg: dict[str, Any], auth: Any) -> None:
            self.config = cfg
            self.auth = auth
            self.running = True
            self.shutdown_reason = ""
            created.append(self)

        async def run(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    monkeypatch.setattr(run_mod, "ensure_polars_max_threads", lambda: None)
    monkeypatch.setattr(
        run_mod,
        "load_engine_config",
        lambda: (real_raw, SimpleNamespace(info=lambda *a: None, critical=lambda *a: None)),
    )
    monkeypatch.setattr(run_mod, "create_authenticated_auth", lambda _c, _l: object())
    monkeypatch.setattr(run_mod, "Orchestrator", _FakeOrchestrator)

    rc = await run_mod.main()
    assert rc == 0
    assert len(created) == 1
    orch = created[0]
    assert orch.runtime_composition.settings.config_hash == orch.config_hash
    assert orch.typed_settings.market.anchor == real_raw["anchor"]
