"""Testes unitarios para TabularGbdtDecisionAdapter, selecao no Orchestrator e log EXEC_SPOT."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import polars as pl
import pytest

from src.application.services.orchestrator import Orchestrator
from src.application.services.orchestrator.execution_orders import place_order
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.market_data import Candle
from src.domain.models.trade import Contract, TradeDirection, TradeStatus
from src.domain.risk.risk_manager import RiskManager
from src.infrastructure.inference.tabular_gbdt_adapter import TabularGbdtDecisionAdapter


def _build_parquet(path, n_bars: int = 320) -> list[Candle]:
    """Gera serie sintetica M5 deterministica em parquet e retorna candles."""
    rows = []
    candles = []
    base = 1794000000
    price = 100.0
    for idx in range(n_bars):
        ep = base + idx * 300
        delta = 0.0 if idx == 150 else (0.4 if idx % 2 == 0 else -0.35)
        op = price
        cl = op + delta
        hi = max(op, cl) + 0.2
        lo = min(op, cl) - 0.2
        price = cl
        rows.append(
            {"symbol": "RB200", "granularity": 300, "epoch": ep, "open": op, "high": hi, "low": lo, "close": cl}
        )
        candles.append(Candle("RB200", op, hi, lo, cl, datetime.fromtimestamp(ep, tz=UTC), ep))
    pl.DataFrame(rows).write_parquet(path)
    return candles


@pytest.mark.asyncio
async def test_tabular_gbdt_adapter_trains_calibrates_and_decides(tmp_path):
    parquet_path = tmp_path / "rb200.parquet"
    candles = _build_parquet(parquet_path, n_bars=320)
    adapter = TabularGbdtDecisionAdapter(parquet_path=str(parquet_path))
    snap = compute_indicators(candles[-120:]).to_dict()
    decision = await adapter.decide("RB200", candles[-120:], snap, {})
    assert decision.symbol == "RB200"
    assert decision.direction in (TradeDirection.CALL, TradeDirection.PUT)
    assert 0.0 <= decision.prob_call <= 1.0
    assert decision.prob_call + decision.prob_put == pytest.approx(1.0)
    assert decision.model_version == "hist_gbdt_calibrated"
    # Segunda chamada reutiliza cache sem retreinar
    decision2 = await adapter.decide("RB200", candles[-120:], snap, {})
    assert decision2.probability == pytest.approx(decision.probability)


@pytest.mark.asyncio
async def test_tabular_gbdt_adapter_validates_missing_or_short_data(tmp_path):
    missing = TabularGbdtDecisionAdapter(parquet_path=str(tmp_path / "missing.parquet"))
    with pytest.raises(FileNotFoundError):
        await missing.decide("RB200", [], {}, {})

    short_path = tmp_path / "short.parquet"
    _build_parquet(short_path, n_bars=150)
    short_adapter = TabularGbdtDecisionAdapter(parquet_path=str(short_path))
    with pytest.raises(ValueError, match="Amostras insuficientes"):
        await short_adapter.decide("RB200", [], {}, {})


def test_orchestrator_selects_tabular_gbdt_adapter_when_configured():
    cfg = {
        "anchor": "RB200",
        "symbols": ["RB200"],
        "trading": {"mode": "demo"},
        "api_config": {"request_timeout_seconds": 30},
        "data_handler": {"buffer_limit": 512, "granularity": 86400, "micro_granularity": 300},
        "laya": {"engine": "hist_gbdt", "tabular_parquet": ".cache/rb200-90d/candles.parquet"},
        "infra": {"enabled": False},
        "risk_management": {"params": {"stake_min": 1.0}},
    }
    orch = Orchestrator(cfg)
    assert isinstance(orch.laya, TabularGbdtDecisionAdapter)
    assert orch.business_instrumentor is orch.business_metrics
    custom = SimpleNamespace()
    assert Orchestrator(cfg, laya=custom).laya is custom


@pytest.mark.asyncio
async def test_place_order_logs_exec_spot_with_candle_close(caplog):
    contract = Contract(
        contract_id=999,
        proposal_id="p1",
        status=TradeStatus.OPEN,
        symbol="RB200",
        direction=TradeDirection.CALL,
        buy_price=10.0,
        payout=19.53,
        stake=10.0,
        expiry_time=1794000300,
        entry_spot=100.25,
    )
    from unittest.mock import MagicMock

    inst = MagicMock()
    orch = SimpleNamespace(
        _active_cycle_id=1,
        config={"orchestrator": {"execution": {}}, "risk_management": {"params": {"stake_min": 1.0}}},
        risk_manager=RiskManager(),
        trade_handler=SimpleNamespace(buy_with_parameters=AsyncMock(return_value=contract)),
        ws=SimpleNamespace(send=AsyncMock(return_value={"proposal_open_contract": {"status": "open"}})),
        trading_transport="ws",
        business_instrumentor=inst,
    )
    executor = SimpleNamespace(orch=orch)
    with caplog.at_level("INFO", logger="AETH"):
        placed = await place_order(
            executor,
            "RB200",
            TradeDirection.CALL,
            10.0,
            metrics={"candle_close": 100.20, "laya_probability": 0.65},
        )
    assert placed is contract
    inst.track_contract_probability.assert_called_once_with(999, 0.65)
    assert "EXEC_SPOT | RB200 CALL | close_t=100.2000 | entry_spot=100.2500 | diff=+0.0500" in caplog.text
