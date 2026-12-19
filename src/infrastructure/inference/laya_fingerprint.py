"""Identidade reproduzível dos escores e da política validada."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.domain.models.laya_execution import (
    laya_contract_duration_seconds,
    laya_cycle_granularity,
    laya_entry_window_seconds,
)


def laya_model_version(model_id: str, revision: str | None, config: dict[str, Any], rubric: str) -> str:
    """Vincula o checkpoint à narrativa, aos indicadores e às regras de seleção."""
    if revision is None:
        return model_id
    laya = config.get("laya", {})
    root = Path(__file__).resolve().parents[2]
    sources = (
        "infrastructure/inference/laya_decision_adapter.py",
        "infrastructure/inference/laya_context.py",
        "infrastructure/inference/laya_narrative.py",
        "infrastructure/inference/laya_rubric.py",
        "domain/indicators/technical_indicators.py",
        "domain/indicators/indicator_config.py",
        "domain/services/laya_skip_policy.py",
        "domain/services/laya_bollinger_policy.py",
    )
    payload = {
        "rubric": rubric,
        "signal_period_seconds": laya_cycle_granularity(config),
        "duration_seconds": laya_contract_duration_seconds(config),
        "sources": [sha256((root / path).read_text(encoding="utf-8").encode()).hexdigest() for path in sources],
        "laya": {key: value for key, value in laya.items() if key not in {"execution_mode", "study_manifest"}},
        "window": laya_entry_window_seconds(config),
        "risk": config.get("risk_management"),
        "slippage": config.get("orchestrator", {}).get("execution", {}).get("max_adverse_spot_slippage_atr"),
    }
    return f"{model_id}@{revision}:{sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()}"
