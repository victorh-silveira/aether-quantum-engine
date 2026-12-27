"""Armazenamento dinamico de kill-switch em Redis com auditoria append-only."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import redis.asyncio as aioredis

from src.infrastructure.serialization import fast_json
from src.shared.settings_io import redact_redis_url, resolve_redis_url


VALID_ACCOUNT_MODES = frozenset({"demo", "real"})


@dataclass(frozen=True, slots=True)
class KillSwitchState:
    """Estado lido do kill-switch manual com semantica fail-closed."""

    active: bool
    unavailable: bool = False
    reason: str = ""
    updated_at: float = 0.0
    account_mode: str = "demo"
    error: str = ""


class KillSwitchStore:
    """Leitor e gravador assincrono de kill-switch em Redis com trilha de auditoria."""

    def __init__(
        self,
        *,
        url: str,
        key_prefix: str = "aether",
        account_mode: str = "demo",
        socket_connect_timeout: float = 1.0,
        socket_timeout: float = 1.0,
    ) -> None:
        self._url = str(url)
        self.endpoint = redact_redis_url(self._url)
        self._prefix = str(key_prefix or "aether").rstrip(":")
        self._account_mode = str(account_mode or "").strip().lower()
        self._invalid_account_mode = self._account_mode not in VALID_ACCOUNT_MODES
        self._socket_connect_timeout = max(0.1, float(socket_connect_timeout))
        self._socket_timeout = max(0.1, float(socket_timeout))
        self.state_key = f"{self._prefix}:kill_switch:{self._account_mode}"
        self.audit_key = f"{self._prefix}:kill_switch:{self._account_mode}:audit"
        self._client: aioredis.Redis | None = None

    async def _ensure_client(self) -> aioredis.Redis:
        """Inicializa o cliente Redis assincrono com timeouts curtos."""
        if self._client is None:
            self._client = aioredis.from_url(
                self._url,
                decode_responses=True,
                socket_connect_timeout=self._socket_connect_timeout,
                socket_timeout=self._socket_timeout,
            )
        return self._client

    async def read_state(self) -> KillSwitchState:
        """Consulta o estado do kill-switch; retorna unavailable=True em falha."""
        if self._invalid_account_mode:
            return KillSwitchState(
                active=False,
                unavailable=True,
                account_mode=self._account_mode,
                error="account_mode_invalido",
            )
        try:
            client = await self._ensure_client()
            raw = await client.get(self.state_key)
        except Exception as exc:
            return KillSwitchState(
                active=False,
                unavailable=True,
                account_mode=self._account_mode,
                error=f"{type(exc).__name__}: {exc}",
            )
        if raw is None:
            return KillSwitchState(active=False, unavailable=False, account_mode=self._account_mode)
        try:
            data = fast_json.loads(raw)
        except Exception as exc:
            return KillSwitchState(
                active=False,
                unavailable=True,
                account_mode=self._account_mode,
                error=f"{type(exc).__name__}: {exc}",
            )
        if not isinstance(data, dict) or not isinstance(data.get("active"), bool):
            return KillSwitchState(
                active=False,
                unavailable=True,
                account_mode=self._account_mode,
                error="payload_invalido",
            )
        return KillSwitchState(
            active=bool(data["active"]),
            unavailable=False,
            reason=str(data.get("reason") or ""),
            updated_at=float(data.get("updated_at") or 0.0),
            account_mode=self._account_mode,
        )

    async def set_state(
        self,
        *,
        active: bool,
        reason: str,
        actor: str = "cli",
        now_epoch: float | None = None,
    ) -> KillSwitchState:
        """Atualiza o kill-switch no Redis e registra evento append-only de auditoria."""
        if self._invalid_account_mode:
            raise ValueError(f"account_mode invalido: {self._account_mode!r}")
        ts = float(time.time() if now_epoch is None else now_epoch)
        clean_reason = str(reason).strip()
        payload = {
            "active": bool(active),
            "reason": clean_reason,
            "updated_at": ts,
            "account_mode": self._account_mode,
            "actor": str(actor),
        }
        encoded = fast_json.dumps(payload)
        client = await self._ensure_client()
        await client.set(self.state_key, encoded)
        await client.rpush(self.audit_key, encoded)
        return KillSwitchState(
            active=bool(active),
            unavailable=False,
            reason=clean_reason,
            updated_at=ts,
            account_mode=self._account_mode,
        )

    async def close(self) -> None:
        """Fecha a conexao Redis se aberta."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def kill_switch_store_from_config(
    config: dict[str, Any],
    *,
    account_mode: str | None = None,
) -> KillSwitchStore:
    """Constroi KillSwitchStore a partir do SSOT de configuracao."""
    redis_cfg = dict((config.get("infra") or {}).get("redis") or {})
    trading_cfg = dict(config.get("trading") or {})
    effective_mode = account_mode if account_mode is not None else trading_cfg.get("mode")
    return KillSwitchStore(
        url=resolve_redis_url(redis_cfg),
        key_prefix=str(redis_cfg.get("key_prefix") or "aether").rstrip(":"),
        account_mode=str(effective_mode or ""),
        socket_connect_timeout=min(1.0, float(redis_cfg.get("socket_connect_timeout_seconds") or 1.0)),
        socket_timeout=min(1.0, float(redis_cfg.get("socket_timeout_seconds") or 1.0)),
    )
