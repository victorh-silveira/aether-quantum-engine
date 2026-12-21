"""Regressão da persistência no encerramento."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


@pytest.mark.asyncio
async def test_parada_regrava_pendencias(monkeypatch):
    """Retenta as gravações antes de fechar Redis sem reaplicar a liquidação."""
    from src.application.services.orchestrator import graceful_shutdown as shutdown

    orch = SimpleNamespace(running=True)
    for name in ("stop_ingestion_watchdog", "cancel_background_tasks", "clear_current_session_redis_keys"):
        monkeypatch.setattr(shutdown, name, AsyncMock())
    save = AsyncMock(return_value=False)
    monkeypatch.setattr(shutdown, "retry_settlement_persistence", save)
    await shutdown.close_infrastructure_connections(orch)
    save.assert_awaited_once_with(orch)
