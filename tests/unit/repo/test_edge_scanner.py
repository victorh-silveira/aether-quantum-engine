"""Testes unitarios da bancada walk-forward `tools.edge_scanner`."""

from __future__ import annotations

from datetime import UTC, datetime

from src.domain.models.market_data import Candle
from tools.edge_scanner import build_feature_table, evaluate_walk_forward, format_scan_table, wilson_ci


def _synthetic_candles(count: int = 620) -> list[Candle]:
    candles: list[Candle] = []
    price = 100.0
    for i in range(count):
        step = 0.25 if (i % 5) < 3 else -0.20
        nxt = price + step
        candles.append(
            Candle(
                "R_10",
                price,
                max(price, nxt) + 0.05,
                min(price, nxt) - 0.05,
                nxt,
                datetime.fromtimestamp(1798400000 + i * 60, tz=UTC),
                1798400000 + i * 60,
            )
        )
        price = nxt
    return candles


def test_wilson_ci_e_walk_forward_purgado():
    """Valida calculo de IC95% Wilson, feature table Polars e relatorio OOS."""
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(70, 100)
    assert 0.59 < lo < 0.65 and 0.75 < hi < 0.80

    cfg = {"laya": {"indicators": {"bars_window": 250}}}
    df = build_feature_table(_synthetic_candles(650), cfg)
    assert df.height >= 350 and "target_call" in df.columns

    rows = evaluate_walk_forward("R_10", 60, df, 0.78)
    assert len(rows) == 4
    table = format_scan_table(rows)
    assert "Continuacao" in table and "LogL2" in table and "GBM" in table

    short_rows = evaluate_walk_forward("R_10", 60, df.head(50), 0.78)
    assert short_rows[0]["model"] == "SemDados" and short_rows[0]["approved"] is False
