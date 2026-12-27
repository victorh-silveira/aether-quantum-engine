"""Exportador de snapshots imutaveis de pesquisa em Parquet particionado por data UTC."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import polars as pl

from src.domain.features.feature_vector import FeatureVector
from src.domain.research.dataset_manifest import DatasetManifest, build_dataset_manifest
from src.domain.research.dataset_schema import validate_table_rows


def feature_vectors_to_rows(
    vectors: Sequence[FeatureVector],
    *,
    rubric_version: str,
    rubric_hash: str,
) -> list[dict[str, Any]]:
    """Converte FeatureVectors para linhas canonicas de Parquet com versao e hashes."""
    rows: list[dict[str, Any]] = []
    for fv in vectors:
        row: dict[str, Any] = {
            "boundary_epoch": fv.boundary_epoch if fv.boundary_epoch is not None else 0,
            "feature_timestamp_epoch": fv.feature_timestamp_epoch if fv.feature_timestamp_epoch is not None else 0.0,
            "feature_version": fv.feature_version,
            "feature_hash": fv.feature_hash(),
            "rubric_version": rubric_version,
            "rubric_hash": rubric_hash,
        }
        row.update(fv.to_canonical_dict())
        rows.append(row)
    return rows


def _partition_date(epoch: int) -> str:
    """Converte epoch UTC inteiro para string YYYY-MM-DD."""
    return datetime.fromtimestamp(int(epoch), tz=UTC).strftime("%Y-%m-%d")


def export_partitioned_parquet(
    rows: Sequence[Mapping[str, Any]],
    root_dir: Path,
    table: str,
    *,
    epoch_field: str = "boundary_epoch",
) -> dict[str, Path]:
    """Grava registros em Parquet particionado por data UTC e retorna caminhos relativos."""
    if not rows:
        return {}
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        day = _partition_date(int(row[epoch_field]))
        buckets.setdefault(day, []).append(dict(row))
    written: dict[str, Path] = {}
    for day, items in sorted(buckets.items()):
        target = root_dir / table / f"date={day}" / "part-000.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(items, strict=False, infer_schema_length=None).write_parquet(target)
        written[f"{table}/date={day}/part-000.parquet"] = target
    return written


def write_dataset_snapshot(
    *,
    root_dir: Path,
    experiment_id: str,
    symbol: str,
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    start_epoch_utc: int,
    end_epoch_utc: int,
    source: str,
    schema_version: str,
    code_commit: str,
    config_hash: str,
    feature_version: str,
    rubric_version: str,
    model_revision: str,
    expected_boundaries: int,
    observed_boundaries: int,
    duplicate_boundaries: int = 0,
    ineligible_boundaries: int = 0,
    artifact_version: str = "",
    validate_schema: bool = True,
    allow_duplicates: bool = False,
) -> DatasetManifest:
    """Exporta todas as tabelas Parquet e persiste manifesto JSON verificavel."""
    if not allow_duplicates and duplicate_boundaries > 0:
        raise ValueError(f"Duplicidades inexplicadas detectadas: {duplicate_boundaries}")
    file_hashes: dict[str, str] = {}
    table_row_counts: dict[str, int] = {}
    for table_name, rows in tables.items():
        if validate_schema:
            validate_table_rows(table_name, rows, allow_duplicates=allow_duplicates)
        table_row_counts[table_name] = len(rows)
        written = export_partitioned_parquet(rows, root_dir, table_name)
        for rel_name, path in written.items():
            file_hashes[rel_name] = sha256(path.read_bytes()).hexdigest()
    manifest = build_dataset_manifest(
        experiment_id=experiment_id,
        symbol=symbol,
        start_epoch_utc=start_epoch_utc,
        end_epoch_utc=end_epoch_utc,
        source=source,
        schema_version=schema_version,
        code_commit=code_commit,
        config_hash=config_hash,
        feature_version=feature_version,
        rubric_version=rubric_version,
        model_revision=model_revision,
        expected_boundaries=expected_boundaries,
        observed_boundaries=observed_boundaries,
        file_hashes=file_hashes,
        duplicate_boundaries=duplicate_boundaries,
        ineligible_boundaries=ineligible_boundaries,
        artifact_version=artifact_version,
        table_row_counts=table_row_counts,
    )
    manifest_path = root_dir / "manifests" / f"{experiment_id}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(manifest)
    payload["file_hashes"] = dict(manifest.file_hashes)
    payload["table_row_counts"] = dict(manifest.table_row_counts)
    payload["coverage_ratio"] = manifest.coverage_ratio
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return manifest
