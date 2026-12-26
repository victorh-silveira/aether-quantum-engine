"""Gerador padronizado de relatorio de experimento (JSON e Markdown)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from src.research.calibration.block_bootstrap import BootstrapCI
from src.research.training.baselines import PolicyEvaluation


def format_experiment_markdown(
    experiment_id: str,
    evaluations: Sequence[PolicyEvaluation],
    *,
    bootstrap_vs_abstain: BootstrapCI | None = None,
    notes: str = "",
) -> str:
    """Formata relatorio comparativo de politicas em Markdown auditavel."""
    lines = [
        f"# Relatorio de Experimento: {experiment_id}",
        "",
        "| Politica | Ciclos | Entradas | Cobertura | V | D | Empates | PnL (u) | Ret/Ciclo | Ret/Stake | MaxDD (u) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ev in evaluations:
        lines.append(
            f"| {ev.policy_name} | {ev.total_cycles} | {ev.trades} | {ev.coverage:.2%} | "
            f"{ev.wins} | {ev.losses} | {ev.ties} | {ev.pnl_units:+.2f} | "
            f"{ev.return_per_cycle:+.4f} | {ev.return_per_stake:+.4f} | {ev.max_drawdown_units:.2f} |"
        )
    if bootstrap_vs_abstain is not None:
        lines.extend(
            [
                "",
                "## Bootstrap Pareado vs Abstencao",
                f"- Diferenca media: `{bootstrap_vs_abstain.mean_diff:+.6f}`",
                f"- IC{int((1.0 - bootstrap_vs_abstain.alpha) * 100)}%: `[{bootstrap_vs_abstain.ci_low:+.6f}, {bootstrap_vs_abstain.ci_high:+.6f}]`",
                f"- Blocos (dias UTC): `{bootstrap_vs_abstain.blocks}` | Replicas: `{bootstrap_vs_abstain.replicas}`",
            ]
        )
    if notes:
        lines.extend(["", "## Observacoes", notes])
    return "\n".join(lines) + "\n"


def write_experiment_report(
    output_dir: Path,
    experiment_id: str,
    evaluations: Sequence[PolicyEvaluation],
    *,
    bootstrap_vs_abstain: BootstrapCI | None = None,
    notes: str = "",
) -> tuple[Path, Path]:
    """Persiste relatorio padronizado em JSON e Markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{experiment_id}.md"
    json_path = output_dir / f"{experiment_id}.json"
    md_path.write_text(
        format_experiment_markdown(experiment_id, evaluations, bootstrap_vs_abstain=bootstrap_vs_abstain, notes=notes),
        encoding="utf-8",
    )
    payload = {
        "experiment_id": experiment_id,
        "evaluations": [asdict(ev) for ev in evaluations],
        "bootstrap_vs_abstain": asdict(bootstrap_vs_abstain) if bootstrap_vs_abstain is not None else None,
        "notes": notes,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return json_path, md_path
