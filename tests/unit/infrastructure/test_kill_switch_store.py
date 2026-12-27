"""Testes unitarios para KillSwitchStore em Redis e CLI tools/kill_switch.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from src.infrastructure.state.kill_switch_store import KillSwitchStore, kill_switch_store_from_config
from tools import kill_switch as kill_switch_cli


class _FakeRedis:
    """Stub minimo de cliente Redis assincrono para testes unitarios."""

    def __init__(self, *, get_value: str | None = None, fail: bool = False) -> None:
        self.get_value = get_value
        self.fail = fail
        self.set_calls: list[tuple[str, str]] = []
        self.rpush_calls: list[tuple[str, str]] = []
        self.closed = False

    async def get(self, _key: str) -> str | None:
        if self.fail:
            raise ConnectionError("redis_offline")
        return self.get_value

    async def set(self, key: str, value: str) -> None:
        self.get_value = value
        self.set_calls.append((key, value))

    async def rpush(self, key: str, value: str) -> None:
        self.rpush_calls.append((key, value))

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_kill_switch_store_read_write_and_fail_closed() -> None:
    """Valida leitura, auditoria append-only e fail-closed em falha ou JSON invalido."""
    store = kill_switch_store_from_config(
        {
            "trading": {"mode": "demo"},
            "infra": {"redis": {"url": "redis://localhost:6379/0", "key_prefix": "aether:"}},
        }
    )
    assert store.state_key == "aether:kill_switch:demo"
    assert store.audit_key == "aether:kill_switch:demo:audit"

    fake = _FakeRedis(get_value=None)
    store._client = fake  # type: ignore[assignment]
    assert (await store.read_state()).active is False
    assert (await store.read_state()).unavailable is False

    written = await store.set_state(active=True, reason="manutencao", now_epoch=1234.0)
    assert written.active is True
    assert len(fake.set_calls) == 1
    assert len(fake.rpush_calls) == 1
    read_back = await store.read_state()
    assert read_back.active is True and read_back.reason == "manutencao"

    store._client = _FakeRedis(get_value="{invalido")  # type: ignore[assignment]
    assert (await store.read_state()).unavailable is True

    store._client = _FakeRedis(get_value='{"active": "nao_bool"}')  # type: ignore[assignment]
    assert (await store.read_state()).unavailable is True

    store._client = _FakeRedis(fail=True)  # type: ignore[assignment]
    assert (await store.read_state()).unavailable is True

    await store.close()


@pytest.mark.asyncio
async def test_kill_switch_store_ensure_client_and_cli(tmp_path: Path) -> None:
    """Valida criacao de cliente via aioredis.from_url e CLI activate/deactivate/status."""
    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text(
        '{"trading":{"mode":"demo"},"infra":{"redis":{"url":"redis://localhost:6379/0","key_prefix":"aether"}}}',
        encoding="utf-8",
    )
    fake = _FakeRedis()
    with patch("src.infrastructure.state.kill_switch_store.aioredis.from_url", return_value=fake):
        store = KillSwitchStore(url="redis://localhost:6379/0")
        assert (await store.read_state()).unavailable is False
        await store.close()
        assert fake.closed is True

        state = await kill_switch_cli.execute_kill_switch_command(
            action="activate", reason="teste", settings_path=cfg_path
        )
        assert state.active is True
        state_off = await kill_switch_cli.execute_kill_switch_command(
            action="deactivate", reason="fim", settings_path=cfg_path
        )
        assert state_off.active is False
        state_status = await kill_switch_cli.execute_kill_switch_command(
            action="status", reason="", settings_path=cfg_path
        )
        assert state_status.active is False

    with pytest.raises(ValueError, match="Acao desconhecida"):
        await kill_switch_cli.execute_kill_switch_command(action="invalid", reason="", settings_path=cfg_path)

    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="settings.json invalido"):
        kill_switch_cli.load_settings(bad_cfg)


def test_kill_switch_cli_main_sync(tmp_path: Path) -> None:
    """Valida retorno de codigo 0 e 1 na CLI sincrona."""
    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text(
        '{"trading":{"mode":"demo"},"infra":{"redis":{"url":"redis://localhost:6379/0","key_prefix":"aether"}}}',
        encoding="utf-8",
    )
    with patch("src.infrastructure.state.kill_switch_store.aioredis.from_url", return_value=_FakeRedis()):
        assert kill_switch_cli.main(["--settings", str(cfg_path), "status"]) == 0
    with patch("src.infrastructure.state.kill_switch_store.aioredis.from_url", return_value=_FakeRedis(fail=True)):
        assert kill_switch_cli.main(["--settings", str(cfg_path), "status"]) == 1


@pytest.mark.asyncio
async def test_kill_switch_invalid_account_mode_fails_closed() -> None:
    """Bloqueia leitura e recusa gravacao quando account_mode e desconhecido ou vazio."""
    for bad_mode in ("", "staging", "paper"):
        store = kill_switch_store_from_config({"trading": {"mode": bad_mode}, "infra": {"redis": {}}})
        state = await store.read_state()
        assert state.unavailable is True
        assert state.error == "account_mode_invalido"
        with pytest.raises(ValueError, match="account_mode invalido"):
            await store.set_state(active=True, reason="teste")


def test_resolve_and_redact_redis_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida resolucao de REDIS_PORT/AETHER_REDIS_URL e redacao de credenciais."""
    from src.shared.settings_io import redact_redis_url, resolve_redis_url

    monkeypatch.delenv("AETHER_REDIS_URL", raising=False)
    monkeypatch.setenv("REDIS_PORT", "6380")
    assert resolve_redis_url({"url": "redis://127.0.0.1:6379/0"}) == "redis://127.0.0.1:6380/0"
    assert resolve_redis_url({"url": "redis://127.0.0.1:6385/0"}) == "redis://127.0.0.1:6385/0"
    monkeypatch.setenv("AETHER_REDIS_URL", "redis://:secret@redis-host:6390/1")
    assert resolve_redis_url({"url": "redis://127.0.0.1:6379/0"}) == "redis://:secret@redis-host:6390/1"
    assert redact_redis_url("redis://user:secret@redis-host:6390/1") == "redis://redis-host:6390/1"
    assert redact_redis_url("not-a-url") == "redis_invalido"
    store = kill_switch_store_from_config({"trading": {"mode": "demo"}, "infra": {"redis": {}}})
    assert store.endpoint == "redis://redis-host:6390/1"
