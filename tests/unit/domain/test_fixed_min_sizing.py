"""Testes de regressao para dimensionamento fixed_min sem escalonamento."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from src.application.services.orchestrator.laya_sizing import quote_laya_sizing
from src.domain.models.laya_execution import LayaEntryWindow
from src.domain.models.trade import TradeDirection
from src.domain.risk.laya_stake import demo_stake_sizing, is_fixed_min_sizing
from src.infrastructure.handlers.laya_study_order import AdverseTickError, resolve_laya_study_quote


def test_fixed_min_ignores_kelly_recovery_and_base_pct() -> None:
    """Garante stake exatamente igual a stake_min mesmo com perda pendente e banca alta."""
    cfg = {
        "sizing": {"mode": "fixed_min"},
        "params": {"stake_min": 1.0, "min_payout_rate": 0.0, "max_stake_pct": 0.05},
        "kelly": {"base_pct": 0.005, "fraction": 0.05, "max_base_pct": 0.0125, "min_edge": 0.0},
        "recovery": {"enabled": True, "method": "loss_plus_win", "max_stake_pct": 0.01},
    }
    assert is_fixed_min_sizing(cfg) is True
    sizing = demo_stake_sizing(
        10000.0,
        0.78,
        cfg,
        "demo_probe",
        0.60,
        1.0,
        pending_loss=250.0,
        initial=False,
    )
    assert sizing.stake == 1.0
    assert sizing.base_stake == 1.0
    assert sizing.source == "FIXED_MIN"

    skipped = demo_stake_sizing(10.0, 0.78, cfg, "demo_probe", 0.60, 1.0)
    assert skipped.stake == 0.0 and skipped.source == "SKIP"


@pytest.mark.asyncio
async def test_quote_laya_sizing_uses_stake_min_and_records_quote_time() -> None:
    """Garante que quote_laya_sizing envia stake_min e registra _last_quote_captured_at."""
    mock_fetch = AsyncMock(return_value={"rate": 0.78, "ask": 1.0})
    orch = SimpleNamespace(
        config={
            "laya": {"contract_duration_seconds": 60},
            "risk_management": {
                "sizing": {"mode": "fixed_min"},
                "params": {"stake_min": 1.0, "min_payout_rate": 0.0, "max_stake_pct": 0.05, "duration": 1},
                "kelly": {"base_pct": 0.005},
            },
        },
        state=SimpleNamespace(balance=5000.0),
        risk_manager=SimpleNamespace(session_trade_count=1, pending_loss=100.0),
        trade_handler=SimpleNamespace(fetch_proposal_snapshot=mock_fetch),
    )
    decision = SimpleNamespace(symbol="R_10", direction="CALL", probability=0.55)
    sizing = await quote_laya_sizing(orch, decision, mode="demo_probe", probability=0.55)
    assert sizing.stake == 1.0
    assert sizing.source == "FIXED_MIN"
    assert getattr(orch, "_last_quote_requested_at", 0.0) > 0.0
    assert getattr(orch, "_last_quote_captured_at", 0.0) >= getattr(orch, "_last_quote_requested_at", 0.0)
    mock_fetch.assert_awaited_once_with("R_10", "CALL", 1.0, {"duration": 1, "duration_unit": "m"})


@pytest.mark.asyncio
async def test_resolve_laya_study_quote_fixed_min_no_retry_and_no_requote() -> None:
    """Em fixed_min, nao faz retry de slippage nem recota se ask > stake_min."""
    evidence = SimpleNamespace(study_id="demo-live")
    window = LayaEntryWindow(int(time.time()), 15, 60)
    params = {
        "_laya_study": evidence,
        "_laya_window": window,
        "stake_min": 1.0,
        "duration": 1,
        "duration_unit": "m",
    }
    handler = SimpleNamespace(
        config={
            "risk_management": {"sizing": {"mode": "fixed_min"}, "params": {"stake_min": 1.0}},
            "orchestrator": {"execution": {"retry_slippage_once": True}},
        }
    )
    with (
        patch(
            "src.infrastructure.handlers.laya_study_order.check_laya_study_quote",
            side_effect=AdverseTickError("slippage"),
        ),
        pytest.raises(AdverseTickError),
    ):
        await resolve_laya_study_quote(handler, "R_10", TradeDirection.CALL, params, {"amount": 1.0}, 5, AsyncMock())

    with (
        patch(
            "src.infrastructure.handlers.laya_study_order.check_laya_study_quote",
            return_value=(("prop-1", 1.5, 2.5, {"spot_time": 100}), 1.0, 0.1),
        ),
        pytest.raises(RuntimeError, match="stake_min"),
    ):
        await resolve_laya_study_quote(handler, "R_10", TradeDirection.CALL, params, {"amount": 1.0}, 5, AsyncMock())
