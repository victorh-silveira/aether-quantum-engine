"""CLI do pipeline offline de treino, calibracao, ablacao e artefato (Fase 4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.research.training.offline_pipeline import run_offline_pipeline


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do pipeline offline."""
    parser = argparse.ArgumentParser(description="Executa pipeline offline sobre snapshot Parquet.")
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--min-support", type=int, default=10)
    parser.add_argument("--bootstrap-replicas", type=int, default=500)
    args = parser.parse_args(argv)
    summary = run_offline_pipeline(
        args.snapshot_dir,
        args.experiment_id,
        args.output_dir,
        seed=args.seed,
        min_support=args.min_support,
        bootstrap_replicas=args.bootstrap_replicas,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
