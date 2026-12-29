"""Testes unitarios da ferramenta de reconhecimento multi-indices `tools.laya_recon`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from src.domain.models.market_data import Candle
from tools.laya_recon import apply_best_asset, evaluate_symbol_candles, format_recon_table, select_best_asset


class _FakeAdapter:
    def __init__(self, orig_call: float = 0.60, mirr_call: float = 0.56) -> None:
        self._orig_call = orig_call
        self._mirr_call = mirr_call
        self._calls = 0

    def _predict_sync(self, symbol: str, candles: list[Candle], ind: dict, cfg: dict) -> SimpleNamespace:
        is_orig = self._calls % 2 == 0
        self._calls += 1
        p_call = self._orig_call if is_orig else self._mirr_call
        return SimpleNamespace(prob_call=p_call, prob_put=1.0 - p_call, confidence=max(p_call, 1.0 - p_call))


def _rising_candles(symbol: str, count: int = 258) -> list[Candle]:
    return [
        Candle(
            symbol,
            100.0 + i * 0.5,
            100.4 + i * 0.5,
            99.8 + i * 0.5,
            100.3 + i * 0.5,
            datetime.fromtimestamp(1798400000 + i * 60, tz=UTC),
            1798400000 + i * 60,
        )
        for i in range(count)
    ]


def test_evaluate_symbol_candles_e_tabela_recon():
    """Calcula metricas de vies/WR simetrico e destaca o melhor ativo na tabela."""
    cfg = {"laya": {"context_candles": 6, "indicators": {"bars_window": 250}}}
    short = evaluate_symbol_candles("R_10", _rising_candles("R_10", 10), _FakeAdapter(), cfg)
    assert short["samples"] == 0

    row_a = evaluate_symbol_candles(
        "1HZ25V", _rising_candles("1HZ25V", 258), _FakeAdapter(0.65, 0.40), cfg, payout_rate=0.78
    )
    row_b = evaluate_symbol_candles(
        "R_10", _rising_candles("R_10", 258), _FakeAdapter(0.55, 0.55), cfg, payout_rate=0.78
    )
    assert row_a["samples"] == 7 and row_a["sym_be_n"] == 7 and row_a["sym_be_wr_pct"] == 100.0
    assert row_a["ev_pct"] > 0.0 and round(row_a["be_pct"], 2) == 56.18
    assert row_b["bias_pp"] > 0.0 and row_b["sym_be_n"] == 0

    table = format_recon_table([row_b, row_a])
    assert "Ativo" in table and "1HZ25V" in table
    assert table.index("1HZ25V") < table.index("R_10")
    assert "RECON_MELHOR_ATIVO | symbol=1HZ25V" in table
    assert select_best_asset([{"symbol": "X", "samples": 0, "sym_be_n": 0}]) is None


def test_apply_best_asset_atualiza_settings(tmp_path: Path):
    """Atualiza anchor e symbols no arquivo JSON alvo."""
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"anchor": "1HZ25V", "symbols": ["1HZ25V"]}), encoding="utf-8")
    apply_best_asset(target, "R_10")
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved == {"anchor": "R_10", "symbols": ["R_10"]}
