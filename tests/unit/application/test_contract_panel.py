"""Exercita o ciclo completo de observação sem transporte de ordens."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from src.application.services.orchestrator.contract_panel import DAY, ContractPanel
from src.shared.paths import repo_path


def settings():
    return json.loads(repo_path("config", "settings.json").read_text())


def sample(epoch):
    q = {"start": epoch, "expiry": epoch + 60, "spot": 100.0, "spot_time": epoch, "ask": 1.0, "payout": 1.8}
    return {
        "epoch": epoch,
        "start": epoch,
        "close": 100.0,
        "atr": 1.0,
        "original": "CALL",
        "original_scores": [0.7, 0.3],
        "pair": {"call": q, "put": q},
        "features": [0.65, 0.35, 0.1],
        "latency": 0.2,
        "signature": "sig",
    }


def _fake_model():
    class _Model:
        metrics = {"call": 0.2, "put": 0.2}

        def __call__(self, x):
            return {"logistic_l2": (0.65, 0.35), "lower": (0.6, 0.3)}

    return _Model()


@pytest.mark.asyncio
async def test_bootstrap():
    archive = AsyncMock()
    archive.latest.return_value = None
    panel = ContractPanel(settings(), archive)
    await panel.load()
    assert await panel.prepare(86400) is True
    row = sample(86400)
    await panel.open(row, 1000)
    assert not panel.last["done"]
    assert row["phase"] == 0
    assert row["reference"]["kind"] == "VIRTUAL"
    assert row["reference"]["side"] is None
    assert "candidate" not in row
    await panel.settle([(86402, 101), (86460, 102)])
    assert panel.last["y"] == 1 and panel.last["done"]
    from src.infrastructure.market.contract_comparison import compare_demo_cycles

    row["demo_status"] = "skipped"
    assert compare_demo_cycles([row], {})["counts"] == {"igual": 1}
    assert panel.last["validation"] == 30 * DAY


@pytest.mark.asyncio
async def test_prepare_branches_and_finish():
    cfg = settings()
    archive = AsyncMock()
    panel = ContractPanel(cfg, archive)
    panel.finished = True
    assert await panel.prepare(DAY) is False

    panel.finished = False
    first = DAY
    start = (first // DAY + 1 + cfg["laya"]["contract_shadow"]["training_days"]) * DAY
    end = start + (2 * cfg["laya"]["contract_shadow"]["days"] + cfg["laya"]["contract_shadow"]["gap_days"]) * DAY
    panel.last = {"first": first, "validation": start, "epoch": start - 60, "done": True}

    archive.rows.return_value = []
    assert await panel.prepare(start + 60) is False
    assert panel.finished is True
    archive.finish.assert_awaited_once()
    assert archive.finish.call_args.args[0]["reason"] == "treino_insuficiente"

    panel.finished = False
    panel.predict = None
    archive.rows.return_value = [{"start": first + 60, "features": [0.1, 0.2], "y": 1}]
    with patch("src.application.services.orchestrator.contract_panel.fit_contract", return_value=_fake_model()):
        assert await panel.prepare(start + 60) is True
    assert panel.predict is not None
    archive.rows.assert_awaited_with(first, start, training=True)
    frozen = panel.predict
    reads = archive.rows.await_count
    assert await panel.prepare(start + 120) is True
    assert panel.predict is frozen
    assert archive.rows.await_count == reads
    assert await panel.prepare(start - 120) is False

    archive.rows.return_value = []
    with (
        patch(
            "src.application.services.orchestrator.contract_panel.report",
            return_value={"status": "inconclusivo", "windows": [{"start": start, "end": start + DAY}]},
        ),
        patch(
            "src.application.services.orchestrator.contract_panel.compare_official",
            new=AsyncMock(return_value={"unresolved": 0, "missing": 0}),
        ),
    ):
        assert await panel.prepare(end) is False
    assert panel.finished is True
    archive.rows.assert_awaited_with(start, end)

    archive.finish.reset_mock()
    with (
        patch(
            "src.application.services.orchestrator.contract_panel.report",
            return_value={"status": "aprovado"},
        ),
        patch(
            "src.application.services.orchestrator.contract_panel.compare_official",
            new=AsyncMock(return_value={"unresolved": 1, "missing": 0}),
        ),
    ):
        await panel._finish(start, end)
    assert archive.finish.call_args.args[0]["status"] == "inconclusivo"


@pytest.mark.asyncio
async def test_open_phase_evaluate_settle_and_restore():
    cfg = settings()
    archive = AsyncMock()
    panel = ContractPanel(cfg, archive)
    first = DAY
    start = (first // DAY + 1 + cfg["laya"]["contract_shadow"]["training_days"]) * DAY
    panel.last = {"first": first, "validation": start, "initial": 1000.0, "phase": 0, "epoch": start - 60, "done": True}
    panel.predict = _fake_model()

    row1 = sample(start)
    await panel.open(row1, 1000.0)
    assert row1["phase"] == 1
    assert set(panel.books) == {"reference", "reference_fixed", "candidate", "candidate_fixed"}
    await panel.settle([(start + 2, 100.0), (start + 60, 99.0)])
    assert row1["y"] == -1
    assert row1["candidate"]["fixed"] == row1["candidate_fixed"]["pnl"]

    saved = json.loads(json.dumps(panel.last))
    archive.latest.return_value = saved
    restored = ContractPanel(cfg, archive)
    await restored.load()
    assert set(restored.books) == set(panel.books)

    restored.predict = _fake_model()
    row2 = sample(start + 60)
    await restored.open(row2, 1000.0)
    await restored.settle(None)
    assert row2["y"] is None

    for key in ("candidate", "reference"):
        restored.books[key].losses = 2
    row3 = sample(start + 120)
    await restored.open(row3, 1000.0)
    assert row3["candidate"]["kind"] in ("TRADE", "SKIP")
    await restored.settle([(start + 122, 100.0), (start + 180, 101.0)])

    for key, book in restored.books.items():
        row3[key]["kind"] = "TRADE"
        book.pending = type(
            "P", (), {"kind": "TRADE", "start": start + 180, "direction": "CALL", "rate": 0.8, "stake": 10.0}
        )()
    restored.last = row3
    await restored.settle([(start + 182, 100.0), (start + 240, 102.0)])
    assert row3["candidate"]["win"] is True
