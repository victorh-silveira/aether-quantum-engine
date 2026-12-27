"""CLI para gerar relatorio pareado da sombra unificada a partir do JSONL."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from src.infrastructure.market.unified_shadow_store import UnifiedShadowStore
from src.research.reports.unified_shadow_report import generate_unified_shadow_report


def main(argv: Sequence[str] | None = None) -> int:
    """Executa leitura do armazenamento JSONL e gera relatorio JSON e Markdown."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--store-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report-id", required=True)
    parser.add_argument("--expected-boundaries", type=int, default=None)
    parser.add_argument("--bootstrap-replicas", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args(argv)

    records = UnifiedShadowStore(args.store_path).load_records()
    result = generate_unified_shadow_report(
        records,
        args.output_dir,
        args.report_id,
        expected_boundaries=args.expected_boundaries,
        bootstrap_replicas=args.bootstrap_replicas,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
