"""CLI para exportacao de janelas do TimescaleDB para snapshots Parquet imutaveis (Fase 2)."""

from __future__ import annotations

import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import asyncpg

from src.research.datasets.parquet_exporter import write_dataset_snapshot


async def export_from_timescale(
    *,
    dsn: str,
    root_dir: Path,
    experiment_id: str,
    symbol: str,
    start_epoch_utc: int,
    end_epoch_utc: int,
    config_path: Path,
    code_commit: str,
) -> dict[str, Any]:
    """Extrai amostras liquidadas do TimescaleDB e gera Parquet particionado com manifesto."""
    conn = await asyncpg.connect(dsn)
    try:
        rows = await conn.fetch(
            "SELECT epoch, payload FROM laya_shadow_samples WHERE epoch >= $1 AND epoch <= $2 ORDER BY epoch",
            int(start_epoch_utc),
            int(end_epoch_utc),
        )
    finally:
        await conn.close()
    decisions: list[dict[str, Any]] = []
    for row in rows:
        raw_payload = row["payload"]
        payload = json.loads(raw_payload) if isinstance(raw_payload, str) else dict(raw_payload)
        decisions.append({"boundary_epoch": int(row["epoch"]), "symbol": symbol, **payload})
    expected = max(0, (int(end_epoch_utc) - int(start_epoch_utc)) // 60 + 1)
    cfg_hash = sha256(config_path.read_bytes()).hexdigest() if config_path.is_file() else "unknown"
    manifest = write_dataset_snapshot(
        root_dir=root_dir,
        experiment_id=experiment_id,
        symbol=symbol,
        tables={"decisions": decisions},
        start_epoch_utc=int(start_epoch_utc),
        end_epoch_utc=int(end_epoch_utc),
        source="timescale:laya_shadow_samples",
        schema_version="v1",
        code_commit=code_commit,
        config_hash=cfg_hash,
        feature_version="fv-m1-v1",
        rubric_version="contract-m1-v1",
        model_revision="convaiinnovations/laya",
        expected_boundaries=max(expected, len(decisions)),
        observed_boundaries=len(decisions),
    )
    return {
        "experiment_id": manifest.experiment_id,
        "observed_boundaries": manifest.observed_boundaries,
        "expected_boundaries": manifest.expected_boundaries,
        "coverage_ratio": manifest.coverage_ratio,
        "digest": manifest.digest,
    }


def main() -> None:
    """Ponto de entrada CLI."""
    parser = argparse.ArgumentParser(description="Exporta janela do TimescaleDB para Parquet imutavel.")
    parser.add_argument("--config", type=Path, default=Path("config/settings.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/research"))
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--symbol", default="R_10")
    parser.add_argument("--start-epoch", type=int, required=True)
    parser.add_argument("--end-epoch", type=int, required=True)
    parser.add_argument("--commit", default="local")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    dsn = str(cfg["infra"]["timescale"]["dsn"])
    summary = asyncio.run(
        export_from_timescale(
            dsn=dsn,
            root_dir=args.output_dir,
            experiment_id=args.experiment_id,
            symbol=args.symbol,
            start_epoch_utc=args.start_epoch,
            end_epoch_utc=args.end_epoch,
            config_path=args.config,
            code_commit=args.commit,
        )
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
