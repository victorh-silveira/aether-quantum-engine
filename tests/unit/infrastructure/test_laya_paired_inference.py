"""Verifica a cobertura M5 e a retomada íntegra do replay com três variantes."""

import json
from types import SimpleNamespace

import pytest

from tools.laya_paired_inference import VARIANTS, eligible_indices, resume_at


def test_epoch_is_decision_boundary_and_requires_contiguous_inputs():
    """Cada previsão requer 250 barras fechadas e a sua própria vela-alvo."""
    start = 900_000
    bars = [SimpleNamespace(epoch=e) for e in range(start - 250 * 300, start + 2 * 300, 300)]
    assert eligible_indices(bars, start, start + 600) == [249, 250]
    assert eligible_indices(bars[:15] + bars[16:], start, start + 600) == []
    with pytest.raises(ValueError, match="alinhado"):
        eligible_indices(bars, start + 1, start + 600)


def test_resume_rejects_incompatible_manifest_and_preserves_complete_batches(tmp_path):
    """Uma interrupção perde somente as linhas do lote que não foi concluído."""
    path = tmp_path / "predictions.jsonl"
    manifest = {"batch_size": 2, "test_protocol": 1}
    epochs = [900_000, 900_300, 900_600, 900_900]
    assert resume_at(path, manifest, epochs) == 0
    rows = [
        {
            "epoch": epoch,
            "variant": variant,
            "direction": "PUT",
            "probability": 0.6,
            "skip_base": False,
            "skip_full": True,
        }
        for epoch in epochs
        for variant in VARIANTS
    ]
    lines = [json.dumps(row) + "\n" for row in rows]
    path.write_text("".join(lines[:7]) + "{", encoding="utf-8")
    assert resume_at(path, manifest, epochs) == 2
    assert path.read_text(encoding="utf-8") == "".join(lines[:6])
    with pytest.raises(ValueError, match="incompatível"):
        resume_at(path, {**manifest, "batch_size": 3}, epochs)
    path.write_text("".join(lines), encoding="utf-8")
    assert resume_at(path, manifest, epochs) == 4
