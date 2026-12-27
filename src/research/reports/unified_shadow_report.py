"""Relatorio pareado automatico da sombra unificada a partir de dados persistidos."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.research.calibration.block_bootstrap import paired_day_block_bootstrap
from src.research.training.models import multiclass_brier_score, multiclass_log_loss


_LABEL_TO_INT: dict[str, int] = {"CALL": 0, "PUT": 1, "EMPATE": 2}


def _max_drawdown_and_streak(
    pnls: Sequence[float], actions: Sequence[str], labels: Sequence[str | None]
) -> tuple[float, int]:
    """Calcula drawdown maximo em unidades de stake e maior sequencia de perdas."""
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    streak = 0
    max_streak = 0
    for pnl, action, label in zip(pnls, actions, labels, strict=True):
        equity += pnl
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        if action != "ABSTAIN" and label is not None:
            if action == label:
                streak = 0
            else:
                streak += 1
                max_streak = max(max_streak, streak)
    return max_dd, max_streak


def _summarize_group(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_boundaries: int,
) -> dict[str, Any]:
    """Consolida metricas operacionais, economicas e de calibracao de um grupo."""
    observed = len(rows)
    gaps = sum(1 for r in rows if r.get("gap_reason"))
    pnls = [float(r["virtual_pnl"]) if r.get("virtual_pnl") is not None else 0.0 for r in rows]
    actions = [str(r["action"]) for r in rows]
    labels = [r.get("label") for r in rows]
    entries = sum(1 for a in actions if a != "ABSTAIN")
    abstentions = observed - entries
    wins = sum(1 for a, lbl in zip(actions, labels, strict=True) if a != "ABSTAIN" and lbl is not None and a == lbl)
    total_pnl = float(sum(pnls))
    max_dd, max_streak = _max_drawdown_and_streak(pnls, actions, labels)

    brier: float | None = None
    log_loss: float | None = None
    if rows and rows[0].get("policy_kind") == "calibrated_ev":
        cal_rows = [
            r
            for r in rows
            if r.get("label") in _LABEL_TO_INT
            and r.get("p_call") is not None
            and r.get("p_put") is not None
            and r.get("p_tie") is not None
        ]
        if cal_rows:
            probs = [[float(r["p_call"]), float(r["p_put"]), float(r["p_tie"])] for r in cal_rows]
            y_true = [_LABEL_TO_INT[str(r["label"])] for r in cal_rows]
            brier = multiclass_brier_score(probs, y_true)
            log_loss = multiclass_log_loss(probs, y_true)

    return {
        "observed_boundaries": observed,
        "coverage": observed / expected_boundaries if expected_boundaries > 0 else 0.0,
        "gaps": gaps,
        "entries": entries,
        "abstentions": abstentions,
        "wins": wins,
        "win_rate": wins / entries if entries > 0 else 0.0,
        "total_pnl": total_pnl,
        "return_per_cycle": total_pnl / observed if observed > 0 else 0.0,
        "return_per_entry": total_pnl / entries if entries > 0 else 0.0,
        "max_drawdown": max_dd,
        "max_loss_streak": max_streak,
        "brier": brier,
        "log_loss": log_loss,
    }


def _bootstrap_comparison(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    replicas: int,
    seed: int,
) -> dict[str, Any] | None:
    """Executa bootstrap pareado por dia UTC em fronteiras comuns."""
    by_ep_a = {int(r["boundary_epoch"]): r for r in rows_a}
    by_ep_b = {int(r["boundary_epoch"]): r for r in rows_b}
    common = sorted(set(by_ep_a) & set(by_ep_b))
    if not common:
        return None
    days = [datetime.fromtimestamp(ep, tz=UTC).strftime("%Y-%m-%d") for ep in common]
    ret_a = [float(by_ep_a[ep]["virtual_pnl"] or 0.0) for ep in common]
    ret_b = [float(by_ep_b[ep]["virtual_pnl"] or 0.0) for ep in common]
    return asdict(paired_day_block_bootstrap(days, ret_a, ret_b, replicas=replicas, seed=seed))


def generate_unified_shadow_report(
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    report_id: str,
    *,
    expected_boundaries: int | None = None,
    bootstrap_replicas: int = 500,
    seed: int = 1729,
) -> dict[str, Any]:
    """Gera relatorio pareado JSON e Markdown a partir dos registros persistidos."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    unique_epochs = {int(r["boundary_epoch"]) for r in records}
    expected = expected_boundaries if expected_boundaries is not None else len(unique_epochs)

    for row in records:
        key = (str(row["policy"]), int(row["gate_threshold"]))
        grouped.setdefault(key, []).append(row)

    policies: dict[str, dict[str, Any]] = {}
    for (policy, gate), grp in sorted(grouped.items()):
        grp_sorted = sorted(grp, key=lambda r: int(r["boundary_epoch"]))
        policies[f"{policy}_gate_{gate}"] = _summarize_group(grp_sorted, expected_boundaries=expected)

    model_g0 = sorted(grouped.get(("model_with_laya", 0), []), key=lambda r: int(r["boundary_epoch"]))
    abstain_g0 = sorted(grouped.get(("abstain", 0), []), key=lambda r: int(r["boundary_epoch"]))
    base_g0 = sorted(grouped.get(("baseline_without_laya", 0), []), key=lambda r: int(r["boundary_epoch"]))

    matched_official = [r for r in records if r.get("official_contract_id") is not None]
    agreed = [r for r in matched_official if r.get("official_agreement") is True]
    reconciliation = {
        "matched_records": len(matched_official),
        "agreed_records": len(agreed),
        "agreement_rate": len(agreed) / len(matched_official) if matched_official else None,
    }

    payload: dict[str, Any] = {
        "report_id": report_id,
        "expected_boundaries": expected,
        "observed_unique_boundaries": len(unique_epochs),
        "policies": policies,
        "bootstrap_vs_abstain": _bootstrap_comparison(model_g0, abstain_g0, replicas=bootstrap_replicas, seed=seed),
        "bootstrap_vs_baseline": _bootstrap_comparison(model_g0, base_g0, replicas=bootstrap_replicas, seed=seed),
        "official_reconciliation": reconciliation,
    }

    json_path = output_dir / f"{report_id}.json"
    md_path = output_dir / f"{report_id}.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        f"# Relatorio Sombra Unificada ({report_id})",
        "",
        f"- Fronteiras esperadas: {expected} | Observadas: {len(unique_epochs)}",
        f"- Reconciliacao oficial: {reconciliation['matched_records']} registros",
        "",
        "| Politica | Obs | Cob | Lacunas | Entradas | Abst | WR | Ret/Ciclo | PnL | DD Max | Brier | LogLoss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in policies.items():
        brier_s = f"{stats['brier']:.4f}" if stats["brier"] is not None else "n/a"
        ll_s = f"{stats['log_loss']:.4f}" if stats["log_loss"] is not None else "n/a"
        lines.append(
            f"| {name} | {stats['observed_boundaries']} | {stats['coverage']:.2%} | {stats['gaps']} | "
            f"{stats['entries']} | {stats['abstentions']} | {stats['win_rate']:.2%} | "
            f"{stats['return_per_cycle']:+.4f} | {stats['total_pnl']:+.2f} | {stats['max_drawdown']:.2f} | "
            f"{brier_s} | {ll_s} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {**payload, "json_path": str(json_path), "md_path": str(md_path)}
