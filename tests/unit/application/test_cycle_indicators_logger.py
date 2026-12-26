"""Testes unitarios para o logger obrigatorio de indicadores e decisao Laya."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from types import SimpleNamespace

from src.application.services.orchestrator.cycle_indicators_logger import (
    log_laya_cycle_decision,
    log_laya_cycle_sizing,
)
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection


def test_log_laya_cycle_decision_and_sizing(caplog):
    """Emite logs INDICATORS, LAYA_DECISION e MODELO formatados com duas casas decimais."""
    logger = logging.getLogger("AETH_TEST_CYCLE_IND")
    logger.setLevel(logging.INFO)
    orch = SimpleNamespace(logger=logger, config={}, _active_cycle_id=7)
    bars = [
        Candle(
            "R_10",
            4970.0 + i * 0.1,
            4971.0 + i * 0.1,
            4969.5 + i * 0.1,
            4970.5 + i * 0.1,
            datetime.fromtimestamp(1_764_000_000 + i * 300, tz=UTC),
            1_764_000_000 + i * 300,
        )
        for i in range(60)
    ]
    snap = compute_indicators(bars)
    dec = LayaDecision("R_10", TradeDirection.PUT, 0.6382, 0.3618, 0.6382, 0.6382, 451.6, {})

    with caplog.at_level(logging.DEBUG, logger="AETH_TEST_CYCLE_IND"):
        log_laya_cycle_decision(orch, snap, dec)
        log_laya_cycle_sizing(orch, dec, stake=72.41, stake_pct=0.0087, balance=8306.67)

    assert "INDICATORS | R_10 M5 | close=" in caplog.text
    assert "TENDENCIA" in caplog.text
    assert "MOMENTUM" in caplog.text
    assert "VOLATILIDADE" in caplog.text
    assert "LAYA_DECISION | R_10 M5 | dir=PUT | score_call=36.18% | score_put=63.82%" in caplog.text
    assert "MODELO       | lat=451.60ms | stake_estimada=$72.41 (0.87%) | banca=$8306.67" in caplog.text
