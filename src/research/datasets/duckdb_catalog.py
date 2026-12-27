"""Catalogo analitico opcional sobre Parquet particionado via DuckDB."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any


_ALLOWED_TABLES = frozenset({"decisions", "quotes", "ticks", "labels", "executions"})


def query_parquet_table(root_dir: Path, table: str, sql: str) -> list[dict[str, Any]]:
    """Executa consulta SQL read-only sobre tabela Parquet particionada via DuckDB."""
    if table not in _ALLOWED_TABLES:
        raise ValueError(f"Tabela invalida para catalogo Parquet: {table}")
    try:
        duckdb = importlib.import_module("duckdb")
    except ImportError as exc:
        raise RuntimeError("Dependencia opcional 'duckdb' nao instalada (extra research)") from exc
    glob_path = (root_dir / table / "date=*" / "*.parquet").as_posix()
    conn = duckdb.connect(":memory:")
    try:
        view_sql = f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{glob_path}', hive_partitioning=true)"  # noqa: S608  # nosec B608
        conn.execute(view_sql)
        cursor = conn.execute(sql)
        cols = [desc[0] for desc in cursor.description]
        return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]
    finally:
        conn.close()


def summarize_proxy_vs_official(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Resume concordancia e divergencia entre rotulo proxy por ticks e liquidacao oficial."""
    total = len(rows)
    if total == 0:
        return {"total": 0, "matched": 0, "diverged": 0, "agreement_rate": 0.0}
    matched = sum(1 for row in rows if row.get("proxy_label") == row.get("official_label"))
    diverged = total - matched
    return {
        "total": total,
        "matched": matched,
        "diverged": diverged,
        "agreement_rate": matched / total,
    }
