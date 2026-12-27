"""CLI para exportacao de janelas do TimescaleDB para snapshots Parquet imutaveis (Fase 2)."""

from __future__ import annotations

import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import asyncpg

from src.domain.research.dataset_schema import (
    DATASET_SCHEMA_VERSION,
    calendar_expected_boundaries,
    compute_boundary_accounting,
)
from src.research.datasets.parquet_exporter import write_dataset_snapshot
from src.research.datasets.quality_report import build_dataset_quality_report, write_quality_report


def _build_tables_from_samples(
    rows: list[Any],
    *,
    symbol: str,
    feature_version: str,
    rubric_version: str,
) -> dict[str, list[dict[str, Any]]]:
    """Converte registros brutos do TimescaleDB para as 5 tabelas contratuais fechadas."""
    decisions: list[dict[str, Any]] = []
    quotes: list[dict[str, Any]] = []
    ticks_rows: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    executions: list[dict[str, Any]] = []
    for row in rows:
        raw_payload = row["payload"]
        payload = json.loads(raw_payload) if isinstance(raw_payload, str) else dict(raw_payload)
        ep = int(row["epoch"])
        eligible = bool(payload.get("eligible", True))
        decisions.append(
            {
                "boundary_epoch": ep,
                "symbol": symbol,
                "feature_version": str(payload.get("feature_version") or feature_version),
                "feature_hash": str(payload.get("feature_hash") or ""),
                "rubric_version": str(payload.get("rubric_version") or rubric_version),
                "rubric_hash": str(payload.get("rubric_hash") or ""),
                "narrative_hash": str(payload.get("narrative_hash") or payload.get("signal_signature") or ""),
                "score_call": float(payload.get("score_call", 0.5)),
                "score_put": float(payload.get("score_put", 0.5)),
                "direction": str(payload.get("direction") or "ABSTAIN"),
                "decision_reason": str(payload.get("decision_reason") or "ok"),
                "eligible": eligible,
            }
        )
        quotes.append(
            {
                "boundary_epoch": ep,
                "symbol": symbol,
                "quote_requested_at_epoch": float(payload.get("quote_requested_at_epoch", float(ep))),
                "quote_captured_at_epoch": float(payload.get("quote_captured_at_epoch", float(ep))),
                "payout_net_call": float(payload.get("payout_net_call", 0.0)),
                "payout_net_put": float(payload.get("payout_net_put", 0.0)),
                "ask_call": float(payload.get("ask_call", 0.0)),
                "ask_put": float(payload.get("ask_put", 0.0)),
                "spot_call": float(payload.get("spot_call", 0.0)),
                "spot_put": float(payload.get("spot_put", 0.0)),
                "quote_valid": bool(payload.get("quote_valid", False)),
            }
        )
        ticks_rows.append(
            {
                "boundary_epoch": ep,
                "symbol": symbol,
                "entry_tick_epoch": int(payload.get("entry_tick_epoch", ep)),
                "entry_tick": float(payload.get("entry_tick", 0.0)),
                "exit_tick_epoch": int(payload.get("exit_tick_epoch", ep + 60)),
                "exit_tick": float(payload.get("exit_tick", 0.0)),
                "ticks_complete": bool(payload.get("ticks_complete", False)),
            }
        )
        labels.append(
            {
                "boundary_epoch": ep,
                "symbol": symbol,
                "proxy_label": payload.get("proxy_label"),
                "official_label": payload.get("official_label"),
                "tie_rule": "tie_loses_both_sides",
                "eligible": eligible,
                "ineligible_reason": str(payload.get("ineligible_reason") or ""),
            }
        )
        executions.append(
            {
                "boundary_epoch": ep,
                "symbol": symbol,
                "contract_id": payload.get("contract_id"),
                "action": str(payload.get("action") or "ABSTAIN"),
                "stake": float(payload.get("stake", 0.0)),
                "payout": float(payload.get("payout", 0.0)),
                "settled": bool(payload.get("settled", False)),
                "pnl": float(payload.get("pnl", 0.0)),
                "slippage_atr": float(payload.get("slippage_atr", 0.0)),
                "execution_reason": str(payload.get("execution_reason") or ""),
            }
        )
    return {
        "decisions": decisions,
        "quotes": quotes,
        "ticks": ticks_rows,
        "labels": labels,
        "executions": executions,
    }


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
    """Extrai amostras liquidadas do TimescaleDB e gera Parquet particionado com manifesto e relatorio."""
    conn = await asyncpg.connect(dsn)
    try:
        rows = await conn.fetch(
            "SELECT epoch, payload FROM laya_shadow_samples WHERE epoch >= $1 AND epoch <= $2 ORDER BY epoch",
            int(start_epoch_utc),
            int(end_epoch_utc),
        )
    finally:
        await conn.close()
    cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    laya_cfg = cfg.get("laya") or {}
    model_revision = str(laya_cfg.get("model_revision") or "")
    if not model_revision:
        raise ValueError("laya.model_revision obrigatoria no settings.json para manifesto")
    feature_version = "fv-m1-v1"
    rubric_version = str((laya_cfg.get("contract_shadow") or {}).get("protocol") or "contract-m1-v1")
    tables = _build_tables_from_samples(
        list(rows),
        symbol=symbol,
        feature_version=feature_version,
        rubric_version=rubric_version,
    )
    expected = calendar_expected_boundaries(int(start_epoch_utc), int(end_epoch_utc), period_seconds=60)
    accounting = compute_boundary_accounting(expected, tables["decisions"])
    cfg_hash = sha256(config_path.read_bytes()).hexdigest() if config_path.is_file() else "unknown"
    manifest = write_dataset_snapshot(
        root_dir=root_dir,
        experiment_id=experiment_id,
        symbol=symbol,
        tables=tables,
        start_epoch_utc=int(start_epoch_utc),
        end_epoch_utc=int(end_epoch_utc),
        source="timescale:laya_shadow_samples",
        schema_version=DATASET_SCHEMA_VERSION,
        code_commit=code_commit,
        config_hash=cfg_hash,
        feature_version=feature_version,
        rubric_version=rubric_version,
        model_revision=model_revision,
        expected_boundaries=accounting.expected_boundaries,
        observed_boundaries=accounting.observed_boundaries,
        duplicate_boundaries=accounting.duplicate_boundaries,
        ineligible_boundaries=accounting.ineligible_boundaries,
        validate_schema=True,
    )
    report = build_dataset_quality_report(manifest, tables, accounting=accounting)
    json_report, md_report = write_quality_report(report, root_dir, experiment_id)
    return {
        "experiment_id": manifest.experiment_id,
        "observed_boundaries": manifest.observed_boundaries,
        "expected_boundaries": manifest.expected_boundaries,
        "missing_boundaries": manifest.missing_boundaries,
        "duplicate_boundaries": manifest.duplicate_boundaries,
        "ineligible_boundaries": manifest.ineligible_boundaries,
        "coverage_ratio": manifest.coverage_ratio,
        "digest": manifest.digest,
        "quality_report_json": str(json_report),
        "quality_report_md": str(md_report),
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


if __name__ == "__main__":  # pragma: no cover
    main()
