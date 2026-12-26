"""Testes unitarios de baselines, purga temporal, bootstrap e relatorio."""

from pathlib import Path

import pytest
from src.research.reports.experiment_report import format_experiment_markdown, write_experiment_report

from src.research.calibration.block_bootstrap import paired_day_block_bootstrap
from src.research.training.baselines import (
    baseline_actions,
    evaluate_policy_actions,
    mean_reversion_actions,
    momentum_actions,
    temporal_purge_split,
)


def test_baselines_and_evaluation():
    """Valida regras economicas (empate perde, abstencao, momentum e reversao)."""
    assert baseline_actions("abstain", 2) == ["ABSTAIN", "ABSTAIN"]
    assert baseline_actions("always_call", 1) == ["CALL"]
    assert baseline_actions("always_put", 1) == ["PUT"]
    with pytest.raises(ValueError, match="negativo"):
        baseline_actions("abstain", -1)

    assert momentum_actions([1.0, -1.0, 0.0]) == ["CALL", "PUT", "ABSTAIN"]
    assert mean_reversion_actions([1.0, -1.0, 0.0]) == ["PUT", "CALL", "ABSTAIN"]

    empty = evaluate_policy_actions("empty", [], [], [])
    assert empty.total_cycles == 0

    with pytest.raises(ValueError, match="tamanho"):
        evaluate_policy_actions("bad", ["CALL"], [], [0.78])

    ev = evaluate_policy_actions(
        "mix",
        ["CALL", "PUT", "CALL", "ABSTAIN"],
        ["CALL", "CALL", "EMPATE", "PUT"],
        [0.78, 0.78, 0.78, 0.78],
    )
    assert ev.trades == 3
    assert ev.wins == 1
    assert ev.losses == 2
    assert ev.ties == 1
    assert ev.coverage == 0.75
    assert ev.pnl_units == pytest.approx(-1.22)
    assert ev.max_drawdown_units == pytest.approx(2.0)

    train_idx, confirm_idx = temporal_purge_split(
        [0, 60, 120, 180, 240],
        train_end_epoch=120,
        purge_seconds=60,
        confirm_start_epoch=180,
    )
    assert train_idx.tolist() == [0, 1]
    assert confirm_idx.tolist() == [3, 4]


def test_block_bootstrap_and_report(tmp_path: Path):
    """Valida bootstrap pareado diario e escrita de relatorio JSON/Markdown."""
    with pytest.raises(ValueError, match="tamanho"):
        paired_day_block_bootstrap(["2026-01-01"], [0.1], [])
    with pytest.raises(ValueError, match="vazias"):
        paired_day_block_bootstrap([], [], [])
    with pytest.raises(ValueError, match="replicas"):
        paired_day_block_bootstrap(["2026-01-01"], [0.1], [0.0], replicas=0)

    ci = paired_day_block_bootstrap(
        ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
        [0.5, 0.6, 0.4, 0.5],
        [0.0, 0.0, 0.0, 0.0],
        replicas=200,
        seed=42,
    )
    assert ci.blocks == 2
    assert ci.ci_low <= ci.mean_diff <= ci.ci_high

    ev = evaluate_policy_actions("demo", ["CALL"], ["CALL"], [0.78])
    md_plain = format_experiment_markdown("exp-1", [ev])
    assert "Relatorio de Experimento: exp-1" in md_plain
    json_path, md_path = write_experiment_report(
        tmp_path,
        "exp-1",
        [ev],
        bootstrap_vs_abstain=ci,
        notes="resultado sintetico",
    )
    assert json_path.is_file()
    assert md_path.is_file()
    assert "Bootstrap Pareado" in md_path.read_text(encoding="utf-8")
