"""Leitura de config/settings.json e resolucao segura de DSN fora do dominio."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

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
