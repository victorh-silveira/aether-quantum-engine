"""Bootstrap de configuracao e autenticacao para run.py (Laya continuo)."""

from __future__ import annotations

import json
import logging
import math
import os
from typing import Any

from src.application.services.auth_manager import AuthManager
from src.presentation.terminal.logger import setup_logger
from src.presentation.terminal.logging_config import resolve_logging_config
from src.shared.paths import REPO_ROOT, repo_path


def load_engine_config() -> tuple[dict[str, Any], logging.Logger]:
    """Carrega config/settings.json e inicializa o logger do motor."""
    os.chdir(REPO_ROOT)
    config_path = repo_path("config", "settings.json")
    with config_path.open(encoding="utf-8") as fh:
        config = json.load(fh)
    if config.get("laya", {}).get("invert_direction_demo") is True and config.get("trading", {}).get("mode") != "demo":
        raise ValueError("O teste de inversao do Laya exige trading.mode=demo")
    laya = config.get("laya", {})
    margin = float(laya.get("minority_margin_demo_pp", 0.0))
    if not 0.0 <= margin <= 100.0:
        raise ValueError("minority_margin_demo_pp exige valor finito entre 0 e 100")
    if margin > 0 and config.get("trading", {}).get("mode") != "demo":
        raise ValueError("O teste de minoria do Laya exige trading.mode=demo")
    bollinger = laya.get("minority_bollinger_demo_max")
    if bollinger is not None:
        if not math.isfinite(float(bollinger)):
            raise ValueError("minority_bollinger_demo_max exige um número finito")
        if config.get("trading", {}).get("mode") != "demo":
            raise ValueError("O teste de Bollinger do Laya exige trading.mode=demo")
        if laya.get("invert_direction_demo") is True:
            raise ValueError("Use apenas uma regra experimental de direcao do Laya")
    if margin > 0 and laya.get("invert_direction_demo") is True:
        raise ValueError("Use apenas uma regra experimental de direcao do Laya")
    log_cfg = resolve_logging_config(config)
    logger = setup_logger(
        "AETH",
        log_file=log_cfg["log_file"],
        level=int(log_cfg["level"]),
        file_level=int(log_cfg["file_level"]),
        quiet_channels=log_cfg["quiet_channels"],
    )
    return config, logger


def create_authenticated_auth(config: dict[str, Any], logger: logging.Logger) -> AuthManager | None:
    """Valida PAT Deriv e retorna AuthManager pronto ou None se falhar."""
    mode = str(config.get("trading", {}).get("mode", "demo"))
    auth = AuthManager(mode=mode, config=config)
    token = auth.get_pat()
    if not token:
        logger.critical("Token Deriv ausente. Defina AETHER_DERIV_PAT no .env.")
        return None
    try:
        auth.rest_client()
    except Exception as exc:
        logger.critical("%s", exc)
        return None
    return auth
