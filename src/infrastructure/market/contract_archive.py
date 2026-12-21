"""Arquivo PostgreSQL isolado por versão do experimento contratual M1."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import asyncpg


_SCHEMA = """
SELECT pg_advisory_xact_lock(hashtext('aether_contract_archive_v1'));
CREATE TABLE IF NOT EXISTS laya_shadow_samples (
    cohort text NOT NULL,
    epoch bigint NOT NULL,
    done boolean NOT NULL,
    payload jsonb NOT NULL,
    PRIMARY KEY (cohort,epoch)
);
CREATE TABLE IF NOT EXISTS laya_shadow_links (
    cohort text NOT NULL,
    epoch bigint NOT NULL,
    contract_id bigint NOT NULL,
    PRIMARY KEY (cohort,epoch)
);
CREATE TABLE IF NOT EXISTS laya_shadow_demo_cycles (
    cohort text NOT NULL,
    epoch bigint NOT NULL,
    status text NOT NULL CHECK (status IN ('skipped','pending')),
    PRIMARY KEY (cohort,epoch)
);
ALTER TABLE laya_shadow_demo_cycles ADD COLUMN IF NOT EXISTS reason text;
CREATE TABLE IF NOT EXISTS laya_shadow_gaps (
    cohort text NOT NULL,
    epoch bigint NOT NULL,
    reason text NOT NULL,
    PRIMARY KEY (cohort,epoch)
);
CREATE TABLE IF NOT EXISTS laya_shadow_results (
    cohort text PRIMARY KEY,
    result jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
"""
_SELECT = """
SELECT CASE WHEN l.contract_id IS NULL THEN s.payload
            ELSE s.payload || jsonb_build_object('contract_id',l.contract_id) END
FROM laya_shadow_samples s
LEFT JOIN laya_shadow_links l USING (cohort,epoch)
WHERE s.cohort=$1
"""
_TRAINING = """
SELECT jsonb_build_object('start',payload->'start','features',payload->'features','y',payload->'y')
FROM laya_shadow_samples s
"""
_EVALUATION = """
WITH boundaries AS (
    SELECT cohort,epoch FROM laya_shadow_samples WHERE cohort=$1 AND epoch >= $2 AND epoch < $3 AND done
    UNION
    SELECT cohort,epoch FROM laya_shadow_demo_cycles WHERE cohort=$1 AND epoch >= $2 AND epoch < $3
    UNION
    SELECT cohort,epoch FROM laya_shadow_links WHERE cohort=$1 AND epoch >= $2 AND epoch < $3
    UNION
    SELECT cohort,epoch FROM laya_shadow_gaps WHERE cohort=$1 AND epoch >= $2 AND epoch < $3
)
SELECT jsonb_build_object('epoch',b.epoch,'signature',s.payload->'signature','y',s.payload->'y',
                         'original',s.payload->'original','demo_sizing',s.payload->'demo_sizing','entry',s.payload->'entry','exit',s.payload->'exit',
                         'reference',s.payload->'reference','candidate',s.payload->'candidate',
                         'demo_status',CASE WHEN l.contract_id IS NOT NULL THEN 'filled' ELSE d.status END,
                         'contract_id',l.contract_id,'shadow_gap',g.reason,'demo_reason',d.reason)
FROM boundaries b
LEFT JOIN laya_shadow_samples s USING (cohort,epoch)
LEFT JOIN laya_shadow_demo_cycles d USING (cohort,epoch)
LEFT JOIN laya_shadow_links l USING (cohort,epoch)
LEFT JOIN laya_shadow_gaps g USING (cohort,epoch)
ORDER BY b.epoch
"""
_INTERVAL = " WHERE s.cohort=$1 AND s.done AND s.epoch >= $2 AND s.epoch < $3 ORDER BY s.epoch"
_SAVE = """
INSERT INTO laya_shadow_samples (cohort,epoch,done,payload)
VALUES ($1,$2,$3,$4)
ON CONFLICT (cohort,epoch) DO UPDATE SET done=TRUE,payload=EXCLUDED.payload
WHERE NOT laya_shadow_samples.done AND EXCLUDED.done
"""


def _encode(payload: dict[str, Any]) -> str:
    """Rejeita números não finitos antes da gravação."""
    return json.dumps(payload, allow_nan=False, separators=(",", ":"))


def _decode(records: list[Any]) -> list[dict[str, Any]]:
    """Decodifica um lote fora do loop da demo."""
    return [json.loads(row[0]) for row in records]


class ContractArchive:
    """Abre uma conexão curta por operação e preserva resultados já consolidados."""

    def __init__(self, dsn: str, key: str) -> None:
        """Seleciona o experimento sem abrir conexões."""
        self._dsn = dsn
        self._key = key
        self._initialized = False

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[asyncpg.Connection]:
        """Serializa a preparação das tabelas entre processos concorrentes."""
        conn = await asyncpg.connect(self._dsn, timeout=5, command_timeout=30)
        try:
            if not self._initialized:
                async with conn.transaction():
                    await conn.execute(_SCHEMA)
                self._initialized = True
            yield conn
        finally:
            await conn.close(timeout=5)

    async def latest(self) -> dict[str, Any] | None:
        """Recupera a fronteira mais recente, inclusive uma simulação pendente."""
        async with self._connection() as db:
            raw = await db.fetchval(_SELECT + " ORDER BY s.epoch DESC LIMIT 1", self._key)
        return json.loads(raw) if raw is not None else None

    async def save(self, row: dict[str, Any]) -> None:
        """Permite apenas a transição de pendente para concluído por fronteira."""
        data = await asyncio.to_thread(_encode, row)
        async with self._connection() as db:
            await db.execute(_SAVE, self._key, row["epoch"], row["done"], data)

    async def rows(self, start: int, end: int, *, training: bool = False) -> list[dict[str, Any]]:
        """Projeta no banco apenas os atributos de treino ou de avaliação, com fim exclusivo."""
        result: list[dict[str, Any]] = []
        query = _TRAINING + _INTERVAL if training else _EVALUATION
        async with self._connection() as db, db.transaction():
            cursor = await db.cursor(query, self._key, start, end)
            while batch := await cursor.fetch(128):
                result.extend(await asyncio.to_thread(_decode, batch))
                await asyncio.sleep(0)
        return result

    async def bind(self, epoch: int, contract_id: int) -> None:
        """Preserva a primeira associação oficial mesmo se a amostra chegar depois."""
        async with self._connection() as db:
            await db.execute(
                "INSERT INTO laya_shadow_links (cohort,epoch,contract_id) VALUES ($1,$2,$3) ON CONFLICT DO NOTHING",
                self._key,
                epoch,
                contract_id,
            )

    async def record_demo_cycle(self, epoch: int, status: str, reason: str | None = None) -> None:
        """Persiste o desfecho sem converter compra pendente em veto."""
        async with self._connection() as db:
            await db.execute(
                """INSERT INTO laya_shadow_demo_cycles (cohort,epoch,status,reason) VALUES ($1,$2,$3,$4)
                ON CONFLICT (cohort,epoch) DO UPDATE SET status=EXCLUDED.status,reason=EXCLUDED.reason
                WHERE EXCLUDED.status='pending'""",
                self._key,
                epoch,
                status,
                reason,
            )

    async def record_gap(self, epoch: int, reason: str) -> None:
        """Registra uma falha de captura sem fabricar uma decisão."""
        async with self._connection() as db:
            await db.execute(
                "INSERT INTO laya_shadow_gaps VALUES ($1,$2,$3) ON CONFLICT DO NOTHING",
                self._key,
                epoch,
                reason,
            )

    async def finish(self, result: dict[str, Any]) -> None:
        """Congela o primeiro relatório do experimento."""
        data = await asyncio.to_thread(_encode, result)
        async with self._connection() as db:
            await db.execute(
                "INSERT INTO laya_shadow_results (cohort,result) VALUES ($1,$2) ON CONFLICT DO NOTHING",
                self._key,
                data,
            )
