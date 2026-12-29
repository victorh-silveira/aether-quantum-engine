"""Testes unitarios da configuracao tipada e imutavel por secao."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.domain.models.typed_settings import parse_typed_settings


def _base_cfg() -> dict:
    return json.loads(Path("config/settings.json").read_text(encoding="utf-8"))


def test_parse_typed_settings_aceita_ssot_atual() -> None:
    """Carrega config/settings.json com hash deterministico e teto global <= 5%."""
    raw = _base_cfg()
    typed = parse_typed_settings(raw)
    assert typed.market.anchor == raw["anchor"]
    assert typed.market.granularity_seconds == 60
    assert typed.risk.max_stake_pct <= 0.05
    assert typed.execution.entry_window_seconds == 15.0
    assert len(typed.config_hash) == 64


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda c: c.update(anchor=""), "anchor obrigatorio"),
        (lambda c: c.update(symbols=["R_25"]), "presente em symbols"),
        (lambda c: c["trading"].update(mode="invalid"), "trading.mode"),
        (lambda c: c["data_handler"].update(micro_granularity=0), "micro_granularity"),
        (lambda c: c["risk_management"]["params"].update(max_stake_pct=0.06), "teto global"),
        (lambda c: c["risk_management"]["params"].update(duration=0), "duration"),
        (lambda c: c["risk_management"]["params"].update(stake_min=0.0), "stake_min"),
        (lambda c: c["risk_management"]["params"].update(stop_win_pct=-0.1), "stop_win_pct"),
        (lambda c: c["laya"].update(execution_mode="invalid"), "execution_mode"),
        (lambda c: c["laya"].update(entry_window_seconds=20.0), "entry_window_seconds"),
        (lambda c: c["orchestrator"]["execution"].update(max_adverse_spot_slippage_atr=-1.0), "slippage"),
    ],
)
def test_parse_typed_settings_rejeita_config_invalida(mutator, match: str) -> None:
    """Bloqueia qualquer combinacao invalida antes da execucao."""
    cfg = _base_cfg()
    mutator(cfg)
    with pytest.raises(ValueError, match=match):
        parse_typed_settings(cfg)
