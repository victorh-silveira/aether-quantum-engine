"""Testes unitarios do composition root hexagonal."""

from collections.abc import AsyncIterator, Mapping
from typing import Any

import pytest

from src.application.composition_root import build_application_container
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle


class _FakeMarket:
    """Adaptador fake de leitura de velas."""

    async def get_latest_candle(self, symbol: str, granularity: int) -> Candle | None:
        return None

    async def stream_candles(self, symbol: str, granularity: int) -> AsyncIterator[Candle]:
        if False:
            yield None  # pragma: no cover


class _FakeQueue:
    """Adaptador fake de fila de liquidacao."""

    async def enqueue(self, contract_id: str, _score: float, payload: Mapping[str, Any]) -> bool:
        return True

    async def pop_due(self, _score: float, limit: int = 32) -> list[Mapping[str, Any]]:
        return []


class _FakeLaya:
    """Adaptador fake de decisao Laya."""

    async def decide(
        self,
        symbol: str,
        candles: list[Candle],
        indicators: dict[str, float],
        settings_context: dict[str, Any],
    ) -> LayaDecision:
        raise NotImplementedError


def test_build_container_success_and_validation():
    """Valida construcao correta e rejeicao de adaptadores invalidos."""
    cfg = {"anchor": "R_10"}
    container = build_application_container(
        market_data=_FakeMarket(),
        settlement_queue=_FakeQueue(),
        laya_decision=_FakeLaya(),
        config=cfg,
    )
    assert container.config == {"anchor": "R_10"}

    with pytest.raises(TypeError, match="MarketCandlePort"):
        build_application_container(
            market_data=object(),  # type: ignore[arg-type]
            settlement_queue=_FakeQueue(),
            laya_decision=_FakeLaya(),
            config=cfg,
        )
    with pytest.raises(TypeError, match="SettlementQueuePort"):
        build_application_container(
            market_data=_FakeMarket(),
            settlement_queue=object(),  # type: ignore[arg-type]
            laya_decision=_FakeLaya(),
            config=cfg,
        )
    with pytest.raises(TypeError, match="LayaDecisionPort"):
        build_application_container(
            market_data=_FakeMarket(),
            settlement_queue=_FakeQueue(),
            laya_decision=object(),  # type: ignore[arg-type]
            config=cfg,
        )
