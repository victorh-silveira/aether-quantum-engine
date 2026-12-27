"""Leitura de config/settings.json e resolucao segura de DSN fora do dominio."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from src.shared.paths import repo_path


def load_settings_json() -> dict[str, Any]:
    """Carrega config/settings.json como dict raiz."""
    path = repo_path("config", "settings.json")
    with path.open(encoding="utf-8") as handle:
        full = json.load(handle)
    if not isinstance(full, dict):
        raise ValueError("settings.json invalido")
    return full


def resolve_timescale_dsn(ts_cfg: Mapping[str, Any] | None = None) -> str:
    """Resolve DSN do TimescaleDB via ambiente (AETHER_PG_*) antes de fallback sem senha."""
    env_dsn = (os.getenv("AETHER_PG_DSN") or "").strip()
    if env_dsn:
        return env_dsn
    pg_password = (os.getenv("AETHER_PG_PASSWORD") or "").strip()
    if pg_password:
        user = (os.getenv("AETHER_PG_USER") or "aether").strip()
        host = (os.getenv("AETHER_PG_HOST") or "localhost").strip()
        port = (os.getenv("AETHER_PG_PORT") or "5432").strip()
        db = (os.getenv("AETHER_PG_DB") or "aether").strip()
        return f"postgresql://{user}:{pg_password}@{host}:{port}/{db}"
    cfg_dsn = str((ts_cfg or {}).get("dsn") or "").strip()
    return cfg_dsn or "postgresql://localhost:5432/aether"


def resolve_redis_url(redis_cfg: Mapping[str, Any] | None = None) -> str:
    """Resolve URL do Redis respeitando AETHER_REDIS_URL ou REDIS_PORT do .env."""
    env_url = (os.getenv("AETHER_REDIS_URL") or "").strip()
    if env_url:
        return env_url
    url = str((redis_cfg or {}).get("url") or "redis://127.0.0.1:6379/0").strip()
    redis_port = (os.getenv("REDIS_PORT") or "").strip()
    if redis_port and ":6379" in url:
        return url.replace(":6379", f":{redis_port}", 1)
    return url


def redact_redis_url(url: str) -> str:
    """Formata URL do Redis para logs sem expor credenciais embutidas."""
    parts = urlsplit(str(url or "").strip())
    if not parts.scheme or not parts.hostname:
        return "redis_invalido"
    port = f":{parts.port}" if parts.port is not None else ""
    path = parts.path or ""
    return f"{parts.scheme}://{parts.hostname}{port}{path}"
