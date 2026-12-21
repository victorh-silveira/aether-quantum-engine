"""Persistência isolada do observador contratual."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.infrastructure.market import contract_archive as archive


@pytest.mark.asyncio
async def test_arquivo(monkeypatch):
    """Lê e grava sem segurar conexão entre ciclos."""
    db = MagicMock()
    db.execute = AsyncMock()
    db.fetchval = AsyncMock(side_effect=[None, '{"epoch":60,"done":false}'])
    db.close = AsyncMock()
    cursor = MagicMock()
    cursor.fetch = AsyncMock(side_effect=[[('{"epoch":60,"contract_id":17}',)], []])
    db.cursor = AsyncMock(return_value=cursor)
    monkeypatch.setattr(archive.asyncpg, "connect", AsyncMock(return_value=db))
    repo = archive.ContractArchive("dsn", "demo")
    assert await repo.latest() is None
    await repo.bind(60, 17)
    await repo.save({"epoch": 60, "done": False})
    assert await repo.latest() == {"epoch": 60, "done": False}
    await repo.save({"epoch": 60, "done": True})
    assert await repo.rows(60, 120) == [{"epoch": 60, "contract_id": 17}]
    query = db.cursor.await_args.args[0]
    assert "features" not in query and "candidate" in query and "contract_id" in query
    cursor.fetch.side_effect = [[('{"start":62,"features":[1],"y":1}',)], []]
    assert await repo.rows(60, 120, training=True) == [{"start": 62, "features": [1], "y": 1}]
    query = db.cursor.await_args.args[0]
    assert "features" in query and "candidate" not in query and "contract_id" not in query
    await repo.record_demo_cycle(60, "pending")
    await repo.record_demo_cycle(60, "skipped")
    statement = db.execute.await_args.args[0]
    assert "WHERE EXCLUDED.status='pending'" in statement
    await repo.record_gap(120, "TimeoutError")
    await repo.finish({"status": "inconclusivo"})
    assert db.close.await_count == 11
    db.execute.side_effect = RuntimeError
    with pytest.raises(RuntimeError):
        await repo.bind(60, 18)
    assert db.close.await_count == 12
