"""Testes unitarios do exportador Parquet e catalogo DuckDB."""

import builtins
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.research.datasets.duckdb_catalog import query_parquet_table, summarize_proxy_vs_official
from src.research.datasets.parquet_exporter import export_partitioned_parquet, write_dataset_snapshot


def test_export_empty_and_partitioned_snapshot(tmp_path: Path):
    """Exporta Parquet particionado por data UTC e gera manifesto JSON verificavel."""
    assert export_partitioned_parquet([], tmp_path, "decisions") == {}
    rows = [
        {"boundary_epoch": 1700000000, "symbol": "R_10", "label": "CALL"},
        {"boundary_epoch": 1700086400, "symbol": "R_10", "label": "PUT"},
    ]
    manifest = write_dataset_snapshot(
        root_dir=tmp_path,
        experiment_id="exp-test",
        symbol="R_10",
        tables={"decisions": rows},
        start_epoch_utc=1700000000,
        end_epoch_utc=1700086400,
        source="synthetic",
        schema_version="v1",
        code_commit="abc123",
        config_hash="cfg123",
        feature_version="fv-m1-v1",
        rubric_version="contract-m1-v1",
        model_revision="rev1",
        expected_boundaries=2,
        observed_boundaries=2,
        validate_schema=False,
    )
    assert manifest.coverage_ratio == 1.0
    assert len(manifest.file_hashes) == 2
    assert (tmp_path / "manifests" / "exp-test.json").is_file()


def test_summarize_proxy_vs_official():
    """Calcula concordancia entre proxy por ticks e liquidacao oficial."""
    empty = summarize_proxy_vs_official([])
    assert empty["total"] == 0
    res = summarize_proxy_vs_official(
        [
            {"proxy_label": "CALL", "official_label": "CALL"},
            {"proxy_label": "PUT", "official_label": "EMPATE"},
        ]
    )
    assert res == {"total": 2, "matched": 1, "diverged": 1, "agreement_rate": 0.5}


def test_query_parquet_table_missing_and_fake_duckdb(tmp_path: Path, monkeypatch):
    """Cobre erro de dependencia opcional e caminho feliz com stub DuckDB."""
    real_import = builtins.__import__

    def _no_duckdb(name, *args, **kwargs):
        if name == "duckdb":
            raise ImportError("missing duckdb")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_duckdb)
    with pytest.raises(RuntimeError, match="duckdb"):
        query_parquet_table(tmp_path, "decisions", "SELECT 1")

    monkeypatch.setattr(builtins, "__import__", real_import)

    class _FakeCursor:
        description = [("n",)]

        def fetchall(self):
            return [(2,)]

    class _FakeConn:
        def __init__(self):
            self.closed = False

        def execute(self, _sql):
            return _FakeCursor()

        def close(self):
            self.closed = True

    fake_duckdb = SimpleNamespace(connect=lambda _dsn: _FakeConn())
    monkeypatch.setitem(sys.modules, "duckdb", fake_duckdb)
    assert query_parquet_table(tmp_path, "decisions", "SELECT COUNT(*) AS n FROM decisions") == [{"n": 2}]
    with pytest.raises(ValueError, match="Tabela invalida"):
        query_parquet_table(tmp_path, "invalid_table", "SELECT 1")
