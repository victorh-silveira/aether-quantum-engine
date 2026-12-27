"""Relatorio de qualidade em JSON e Markdown para snapshots contratuais (Fase 2)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.domain.research.dataset_manifest import DatasetManifest
from src.domain.research.dataset_schema import BoundaryAccounting
from src.research.datasets.duckdb_catalog import summarize_proxy_vs_official


def _mean_or_zero(values: Sequence[float]) -> float:
    """Retorna media simples ou zero quando a sequencia estiver vazia."""
    return sum(values) / len(values) if values else 0.0


def build_dataset_quality_report(
    manifest: DatasetManifest,
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    accounting: BoundaryAccounting,
) -> dict[str, Any]:
    """Calcula metricas de cobertura, duplicidade, nulos, atraso, payout e sensibilidade."""
    decisions = tables.get("decisions", ())
    quotes = tables.get("quotes", ())
    ticks_rows = tables.get("ticks", ())
    labels = tables.get("labels", ())
    executions = tables.get("executions", ())

    null_counts = {
        table_name: sum(1 for row in rows for val in row.values() if val is None) for table_name, rows in tables.items()
    }
    quote_delays = [
        max(0.0, float(row["quote_captured_at_epoch"]) - float(row["quote_requested_at_epoch"]))
        for row in quotes
        if row.get("quote_captured_at_epoch") is not None and row.get("quote_requested_at_epoch") is not None
    ]
    missing_quotes = sum(1 for row in quotes if not bool(row.get("quote_valid", False)))
    missing_ticks = sum(1 for row in ticks_rows if not bool(row.get("ticks_complete", False)))
    missing_settlements = sum(1 for row in executions if not bool(row.get("settled", False)))

    label_dist = {"CALL": 0, "PUT": 0, "EMPATE": 0}
    for row in labels:
        lbl = row.get("official_label") or row.get("proxy_label")
        if lbl in label_dist:
            label_dist[str(lbl)] += 1

    payouts_call = [
        float(row["payout_net_call"])
        for row in quotes
        if row.get("payout_net_call") is not None and float(row["payout_net_call"]) > 0.0
    ]
    payouts_put = [
        float(row["payout_net_put"])
        for row in quotes
        if row.get("payout_net_put") is not None and float(row["payout_net_put"]) > 0.0
    ]
    slippages = [float(row["slippage_atr"]) for row in executions if row.get("slippage_atr") is not None]
    proxy_vs_official = summarize_proxy_vs_official([dict(r) for r in labels if r.get("official_label") is not None])
    observed_pnl = sum(float(row["pnl"]) for row in executions if row.get("pnl") is not None)
    gap_penalty = float(accounting.eligible_missing_boundaries)

    return {
        "experiment_id": manifest.experiment_id,
        "symbol": manifest.symbol,
        "schema_version": manifest.schema_version,
        "feature_version": manifest.feature_version,
        "rubric_version": manifest.rubric_version,
        "model_revision": manifest.model_revision,
        "manifest_digest": manifest.digest,
        "coverage": {
            "expected_boundaries": accounting.expected_boundaries,
            "observed_boundaries": accounting.observed_boundaries,
            "missing_boundaries": accounting.missing_boundaries,
            "duplicate_boundaries": accounting.duplicate_boundaries,
            "ineligible_boundaries": accounting.ineligible_boundaries,
            "eligible_missing_boundaries": accounting.eligible_missing_boundaries,
            "coverage_ratio": manifest.coverage_ratio,
        },
        "null_counts": null_counts,
        "decision_count": len(decisions),
        "avg_quote_delay_seconds": _mean_or_zero(quote_delays),
        "max_quote_delay_seconds": max(quote_delays) if quote_delays else 0.0,
        "missing_quotes": missing_quotes,
        "missing_ticks": missing_ticks,
        "missing_settlements": missing_settlements,
        "label_distribution": label_dist,
        "avg_payout_net_call": _mean_or_zero(payouts_call),
        "avg_payout_net_put": _mean_or_zero(payouts_put),
        "avg_slippage_atr": _mean_or_zero(slippages),
        "max_slippage_atr": max(slippages) if slippages else 0.0,
        "proxy_vs_official": proxy_vs_official,
        "gap_as_loss_sensitivity": {
            "observed_pnl_units": observed_pnl,
            "eligible_missing_boundaries": accounting.eligible_missing_boundaries,
            "penalized_pnl_units": observed_pnl - gap_penalty,
        },
    }


def render_quality_report_markdown(report: Mapping[str, Any]) -> str:
    """Renderiza relatorio de qualidade em Markdown legivel e auditavel."""
    cov = report["coverage"]
    dist = report["label_distribution"]
    pvo = report["proxy_vs_official"]
    sens = report["gap_as_loss_sensitivity"]
    lines = [
        f"# Relatorio de Qualidade do Dataset — {report['experiment_id']}",
        "",
        f"- **Ativo:** `{report['symbol']}` | **Schema:** `{report['schema_version']}`",
        f"- **Feature/Rubrica:** `{report['feature_version']}` / `{report['rubric_version']}`",
        f"- **Revisao Laya:** `{report['model_revision']}`",
        f"- **Digest:** `{report['manifest_digest']}`",
        "",
        "## Cobertura e Integridade de Fronteiras",
        "",
        f"- Esperadas (calendario): **{cov['expected_boundaries']}**",
        f"- Observadas: **{cov['observed_boundaries']}** ({cov['coverage_ratio']:.2%})",
        f"- Ausentes: **{cov['missing_boundaries']}** | Duplicadas: **{cov['duplicate_boundaries']}** | Inelegiveis: **{cov['ineligible_boundaries']}**",
        f"- Cotacoes ausentes: **{report['missing_quotes']}** | Ticks ausentes: **{report['missing_ticks']}** | Liquidacoes ausentes: **{report['missing_settlements']}**",
        f"- Atraso medio de cotacao: **{report['avg_quote_delay_seconds']:.3f}s** (max **{report['max_quote_delay_seconds']:.3f}s**)",
        "",
        "## Distribuicao Contratual, Payout e Derrapagem",
        "",
        f"- CALL={dist['CALL']} | PUT={dist['PUT']} | EMPATE={dist['EMPATE']}",
        f"- Payout liquido medio CALL: **{report['avg_payout_net_call']:.4f}** | PUT: **{report['avg_payout_net_put']:.4f}**",
        f"- Derrapagem media: **{report['avg_slippage_atr']:.4f} ATR** (max **{report['max_slippage_atr']:.4f} ATR**)",
        f"- Proxy vs Oficial: concordancia **{pvo['agreement_rate']:.2%}** ({pvo['matched']}/{pvo['total']}, divergencias={pvo['diverged']})",
        "",
        "## Sensibilidade Lacuna como Perda",
        "",
        f"- PnL observado: **{sens['observed_pnl_units']:+.2f}**",
        f"- Lacunas elegiveis tratadas como perda (-1.0): **{sens['eligible_missing_boundaries']}**",
        f"- PnL penalizado: **{sens['penalized_pnl_units']:+.2f}**",
        "",
    ]
    return "\n".join(lines)


def write_quality_report(
    report: Mapping[str, Any],
    output_dir: Path,
    experiment_id: str,
) -> tuple[Path, Path]:
    """Grava relatorios de qualidade em JSON e Markdown."""
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"{experiment_id}_quality.json"
    md_path = reports_dir / f"{experiment_id}_quality.md"
    json_path.write_text(json.dumps(dict(report), indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_quality_report_markdown(report), encoding="utf-8")
    return json_path, md_path
