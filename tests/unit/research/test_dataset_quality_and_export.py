"""Testes de exportacao Parquet 5 tabelas, relatorio de qualidade, DuckDB/Polars e CLI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import polars as pl
import pytest

from src.domain.research.dataset_manifest import verify_snapshot_files
from src.domain.research.dataset_schema import (
    DATASET_SCHEMA_VERSION,
    calendar_expected_boundaries,
    compute_boundary_accounting,
)
from src.research.datasets.duckdb_catalog import query_parquet_table
from src.research.datasets.parquet_exporter import write_dataset_snapshot
from src.research.datasets.quality_report import build_dataset_quality_report, write_quality_report
from tools import export_research_dataset


def _sample_tables() -> dict[str, list[dict[str, object]]]:
    ep1 = 1_764_000_000
    ep2 = 1_764_000_060
    return {
        "decisions": [
            {
                "boundary_epoch": ep1,
                "symbol": "R_10",
                "feature_version": "fv-m1-v1",
                "feature_hash": "fh1",
                "rubric_version": "contract-m1-v1",
                "rubric_hash": "rh1",
                "narrative_hash": "nh1",
                "score_call": 0.58,
                "score_put": 0.42,
                "direction": "CALL",
                "decision_reason": "ok",
                "eligible": True,
            },
            {
                "boundary_epoch": ep2,
                "symbol": "R_10",
                "feature_version": "fv-m1-v1",
                "feature_hash": "fh2",
                "rubric_version": "contract-m1-v1",
                "rubric_hash": "rh1",
                "narrative_hash": "nh2",
                "score_call": 0.50,
                "score_put": 0.50,
                "direction": "ABSTAIN",
                "decision_reason": "ineligible",
                "eligible": False,
            },
        ],
        "quotes": [
            {
                "boundary_epoch": ep1,
                "symbol": "R_10",
                "quote_requested_at_epoch": float(ep1),
                "quote_captured_at_epoch": float(ep1) + 0.5,
                "payout_net_call": 0.78,
                "payout_net_put": 0.78,
                "ask_call": 1.0,
                "ask_put": 1.0,
                "spot_call": 5000.1,
                "spot_put": 5000.1,
                "quote_valid": True,
            },
            {
                "boundary_epoch": ep2,
                "symbol": "R_10",
                "quote_requested_at_epoch": float(ep2),
                "quote_captured_at_epoch": float(ep2) + 1.5,
                "payout_net_call": 0.0,
                "payout_net_put": 0.0,
                "ask_call": 0.0,
                "ask_put": 0.0,
                "spot_call": 0.0,
                "spot_put": 0.0,
                "quote_valid": False,
            },
        ],
        "ticks": [
            {
                "boundary_epoch": ep1,
                "symbol": "R_10",
                "entry_tick_epoch": ep1,
                "entry_tick": 5000.1,
                "exit_tick_epoch": ep1 + 60,
                "exit_tick": 5001.2,
                "ticks_complete": True,
            },
            {
                "boundary_epoch": ep2,
                "symbol": "R_10",
                "entry_tick_epoch": ep2,
                "entry_tick": 5001.2,
                "exit_tick_epoch": ep2 + 60,
                "exit_tick": 5001.2,
                "ticks_complete": True,
            },
        ],
        "labels": [
            {
                "boundary_epoch": ep1,
                "symbol": "R_10",
                "proxy_label": "CALL",
                "official_label": "CALL",
                "tie_rule": "tie_loses_both_sides",
                "eligible": True,
                "ineligible_reason": "",
            },
            {
                "boundary_epoch": ep2,
                "symbol": "R_10",
                "proxy_label": "EMPATE",
                "official_label": "EMPATE",
                "tie_rule": "tie_loses_both_sides",
                "eligible": False,
                "ineligible_reason": "janela_atrasada",
            },
        ],
        "executions": [
            {
                "boundary_epoch": ep1,
                "symbol": "R_10",
                "contract_id": 12345,
                "action": "CALL",
                "stake": 1.0,
                "payout": 1.78,
                "settled": True,
                "pnl": 0.78,
                "slippage_atr": 0.02,
                "execution_reason": "ok",
            },
            {
                "boundary_epoch": ep2,
                "symbol": "R_10",
                "contract_id": None,
                "action": "ABSTAIN",
                "stake": 0.0,
                "payout": 0.0,
                "settled": False,
                "pnl": 0.0,
                "slippage_atr": 0.0,
                "execution_reason": "ineligible",
            },
        ],
    }


def test_five_table_parquet_export_polars_reopen_and_quality_report(tmp_path: Path) -> None:
    """Exporta 5 tabelas, reabre via Polars, verifica manifesto e gera relatorio com sensibilidade."""
    tables = _sample_tables()
    ep1 = 1_764_000_000
    ep3 = 1_764_000_120
    expected = calendar_expected_boundaries(ep1, ep3, period_seconds=60)
    accounting = compute_boundary_accounting(expected, tables["decisions"])

    manifest = write_dataset_snapshot(
        root_dir=tmp_path,
        experiment_id="snap-real-1",
        symbol="R_10",
        tables=tables,
        start_epoch_utc=ep1,
        end_epoch_utc=ep3,
        source="timescale:laya_shadow_samples",
        schema_version=DATASET_SCHEMA_VERSION,
        code_commit="abc123",
        config_hash="cfg123",
        feature_version="fv-m1-v1",
        rubric_version="contract-m1-v1",
        model_revision="ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
        expected_boundaries=accounting.expected_boundaries,
        observed_boundaries=accounting.observed_boundaries,
        duplicate_boundaries=accounting.duplicate_boundaries,
        ineligible_boundaries=accounting.ineligible_boundaries,
        validate_schema=True,
    )
    assert verify_snapshot_files(manifest, tmp_path) is True
    assert manifest.expected_boundaries == 3
    assert manifest.observed_boundaries == 2
    assert manifest.missing_boundaries == 1

    for table in ("decisions", "quotes", "ticks", "labels", "executions"):
        df = pl.read_parquet(tmp_path / table / "date=*" / "*.parquet")
        assert df.height == 2

    fake_cursor = SimpleNamespace(description=[("boundary_epoch",)], fetchall=lambda: [(ep1,), (ep1 + 60,)])
    fake_conn = SimpleNamespace(execute=MagicMock(return_value=fake_cursor), close=MagicMock())
    fake_duckdb = SimpleNamespace(connect=MagicMock(return_value=fake_conn))
    with patch("src.research.datasets.duckdb_catalog.importlib.import_module", return_value=fake_duckdb):
        rows = query_parquet_table(tmp_path, "executions", "SELECT boundary_epoch FROM executions")
        assert len(rows) == 2

    report = build_dataset_quality_report(manifest, tables, accounting=accounting)
    assert report["label_distribution"] == {"CALL": 1, "PUT": 0, "EMPATE": 1}
    assert report["avg_payout_net_put"] == pytest.approx(0.78)
    assert report["missing_quotes"] == 1
    assert report["missing_settlements"] == 1
    assert report["gap_as_loss_sensitivity"]["eligible_missing_boundaries"] == 1
    assert report["gap_as_loss_sensitivity"]["penalized_pnl_units"] == pytest.approx(-0.22)

    json_p, md_p = write_quality_report(report, tmp_path, "snap-real-1")
    assert json.loads(json_p.read_text(encoding="utf-8"))["experiment_id"] == "snap-real-1"
    assert "Sensibilidade Lacuna como Perda" in md_p.read_text(encoding="utf-8")

    empty_lbl_report = build_dataset_quality_report(
        manifest,
        {**tables, "labels": [{"boundary_epoch": ep1, "symbol": "R_10", "proxy_label": None, "official_label": None}]},
        accounting=accounting,
    )
    assert empty_lbl_report["label_distribution"] == {"CALL": 0, "PUT": 0, "EMPATE": 0}


@pytest.mark.asyncio
async def test_trading_cycle_entry_without_runtime_instrumentor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cobre ramo de telemetria quando business_instrumentor nao possui runtime."""
    from src.application.services.orchestrator import trading_cycle_entry as cycle
    from src.domain.features.schema import LEGACY_TO_SEMANTIC
    from src.domain.models.laya_decision import LayaDecision
    from src.domain.models.trade import TradeDirection
    from src.infrastructure.handlers.trade_handler_errors import SignalExpiredError
    from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence

    boundary = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: boundary + 1)
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.65, 0.65, 0.35, 0.65, 1, {})
    snapshot = SimpleNamespace(to_dict=lambda: dict.fromkeys(LEGACY_TO_SEMANTIC, 1.0), atr_14=1.0)
    monkeypatch.setattr(cycle, "compute_indicators", lambda *_: snapshot)
    monkeypatch.setattr(cycle.laya_cycle_audit, "apply_demo_decision_policy", lambda *a: (decision, None))
    monkeypatch.setattr(cycle, "log_laya_cycle_decision", MagicMock())
    monkeypatch.setattr(cycle, "log_laya_cycle_sizing", MagicMock())
    monkeypatch.setattr(cycle, "evaluate_laya_skip", lambda *a, **k: SimpleNamespace(should_skip=False, reason="ok"))
    monkeypatch.setattr(cycle, "study_evidence", lambda *_: LayaStudyEvidence("estudo", "demo", "modelo", "demo_probe"))
    monkeypatch.setattr(
        cycle, "quote_laya_sizing", AsyncMock(return_value=SimpleNamespace(stake=1.0, edge=0.0, payout_rate=0.78))
    )
    orch = SimpleNamespace(
        config={"laya": {"execution_mode": "demo_probe"}, "risk_management": {"params": {"min_payout_rate": 0.0}}},
        anchor="R_10",
        logger=MagicMock(),
        laya=SimpleNamespace(decide=AsyncMock(return_value=decision)),
        state=SimpleNamespace(balance=100.0),
        executor=SimpleNamespace(execute_laya_order=AsyncMock(side_effect=SignalExpiredError())),
        business_instrumentor=SimpleNamespace(record_inference_radar=MagicMock(), record_cycle=MagicMock()),
    )
    candles = [SimpleNamespace(epoch=boundary - 300, close=100.0)]
    assert not await cycle._execute_laya_cycle(orch, candles)
    assert orch.business_instrumentor.record_inference_radar.call_count == 2


@pytest.mark.asyncio
async def test_export_from_timescale_uses_pinned_revision_and_calendar(tmp_path: Path) -> None:
    """Garante uso de model_revision fixada, calendario sem mascaramento e relatorio."""
    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text(
        json.dumps(
            {
                "laya": {
                    "model_revision": "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
                    "contract_shadow": {"protocol": "contract-m1-v1"},
                }
            }
        ),
        encoding="utf-8",
    )
    ep1 = 1_764_000_000
    fake_rows = [
        {"epoch": ep1, "payload": json.dumps({"direction": "CALL", "proxy_label": "CALL", "official_label": "CALL"})},
    ]
    fake_conn = SimpleNamespace(fetch=AsyncMock(return_value=fake_rows), close=AsyncMock())
    with patch("tools.export_research_dataset.asyncpg.connect", AsyncMock(return_value=fake_conn)):
        summary = await export_research_dataset.export_from_timescale(
            dsn="postgresql://localhost/test",
            root_dir=tmp_path / "out",
            experiment_id="exp-ts-1",
            symbol="R_10",
            start_epoch_utc=ep1,
            end_epoch_utc=ep1 + 120,
            config_path=cfg_path,
            code_commit="deadbeef",
        )
    assert summary["expected_boundaries"] == 3
    assert summary["observed_boundaries"] == 1
    assert summary["missing_boundaries"] == 2
    manifest_json = json.loads((tmp_path / "out" / "manifests" / "exp-ts-1.json").read_text(encoding="utf-8"))
    assert manifest_json["model_revision"] == "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"

    bad_cfg = tmp_path / "bad_settings.json"
    bad_cfg.write_text(json.dumps({"laya": {}}), encoding="utf-8")
    with (
        patch("tools.export_research_dataset.asyncpg.connect", AsyncMock(return_value=fake_conn)),
        pytest.raises(ValueError, match="model_revision"),
    ):
        await export_research_dataset.export_from_timescale(
            dsn="postgresql://localhost/test",
            root_dir=tmp_path / "out2",
            experiment_id="exp-ts-bad",
            symbol="R_10",
            start_epoch_utc=ep1,
            end_epoch_utc=ep1 + 60,
            config_path=bad_cfg,
            code_commit="deadbeef",
        )


def test_export_research_dataset_main_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida invocacao CLI main() de tools/export_research_dataset.py."""
    cfg_path = tmp_path / "settings.json"
    cfg_path.write_text(json.dumps({"infra": {"timescale": {"dsn": "postgresql://localhost/x"}}}), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "export_research_dataset.py",
            "--config",
            str(cfg_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--experiment-id",
            "cli-1",
            "--start-epoch",
            "60",
            "--end-epoch",
            "120",
        ],
    )
    with patch(
        "tools.export_research_dataset.export_from_timescale",
        AsyncMock(return_value={"experiment_id": "cli-1"}),
    ):
        export_research_dataset.main()


def test_build_tables_canonical_features_explicit_nulls_and_backup_restore(tmp_path: Path) -> None:
    """Garante features canonicas em decisions, nulos explicitos, bloqueio de duplicidade e backup."""
    import shutil

    from src.domain.features.schema import CANONICAL_FEATURE_ORDER

    ep1 = 1_764_000_000
    ep2 = 1_764_000_060
    ep3 = 1_764_000_120
    full_feats = dict.fromkeys(CANONICAL_FEATURE_ORDER, 1.25)
    rows = [
        {
            "epoch": ep1,
            "payload": json.dumps(
                {
                    "features": full_feats,
                    "score_call": 0.61,
                    "score_put": 0.39,
                    "direction": "CALL",
                    "payout_net_call": 0.78,
                    "payout_net_put": 0.78,
                    "quote_valid": True,
                    "entry_tick_epoch": ep1,
                    "entry_tick": 5000.0,
                    "exit_tick_epoch": ep1 + 60,
                    "exit_tick": 5001.0,
                    "ticks_complete": True,
                    "proxy_label": "CALL",
                    "official_label": "CALL",
                    "stake": 1.0,
                    "payout": 1.78,
                    "settled": True,
                    "pnl": 0.78,
                    "slippage_atr": 0.01,
                }
            ),
        },
        {"epoch": ep2, "payload": json.dumps({"direction": "ABSTAIN"})},
        {"epoch": ep3, "payload": json.dumps({"features": {"ema_3": 1.0}})},
    ]
    tables = export_research_dataset._build_tables_from_samples(
        rows, symbol="R_10", feature_version="fv-m1-v1", rubric_version="contract-m1-v1"
    )
    assert tables["decisions"][0]["eligible"] is True
    assert tables["decisions"][0]["ema_3"] == 1.25
    assert len(tables["decisions"][0]["feature_hash"]) == 16
    assert tables["decisions"][1]["eligible"] is False
    assert tables["decisions"][1]["ema_3"] is None
    assert tables["decisions"][1]["score_call"] is None
    assert tables["quotes"][1]["payout_net_call"] is None
    assert tables["quotes"][1]["quote_valid"] is False
    assert tables["ticks"][1]["entry_tick"] is None
    assert tables["ticks"][1]["ticks_complete"] is False
    assert tables["labels"][1]["ineligible_reason"] == "missing_features"
    assert tables["labels"][2]["ineligible_reason"] == "invalid_features"
    assert tables["executions"][1]["pnl"] is None

    with pytest.raises(ValueError, match="Duplicidades inexplicadas"):
        write_dataset_snapshot(
            root_dir=tmp_path / "dup1",
            experiment_id="dup-1",
            symbol="R_10",
            tables=tables,
            start_epoch_utc=ep1,
            end_epoch_utc=ep3,
            source="test",
            schema_version=DATASET_SCHEMA_VERSION,
            code_commit="c1",
            config_hash="cfg",
            feature_version="fv-m1-v1",
            rubric_version="contract-m1-v1",
            model_revision="rev1",
            expected_boundaries=3,
            observed_boundaries=3,
            duplicate_boundaries=1,
        )

    snap_dir = tmp_path / "snap"
    manifest = write_dataset_snapshot(
        root_dir=snap_dir,
        experiment_id="backup-1",
        symbol="R_10",
        tables=tables,
        start_epoch_utc=ep1,
        end_epoch_utc=ep3,
        source="test",
        schema_version=DATASET_SCHEMA_VERSION,
        code_commit="c1",
        config_hash="cfg",
        feature_version="fv-m1-v1",
        rubric_version="contract-m1-v1",
        model_revision="rev1",
        expected_boundaries=3,
        observed_boundaries=3,
        duplicate_boundaries=0,
        allow_duplicates=True,
    )
    backup_dir = tmp_path / "backup"
    shutil.copytree(snap_dir, backup_dir)
    assert verify_snapshot_files(manifest, backup_dir) is True
    first_parquet = next(backup_dir.rglob("*.parquet"))
    first_parquet.write_bytes(b"corrupted")
    assert verify_snapshot_files(manifest, backup_dir) is False


def test_real_laya_shadow_samples_payload_missing_label_and_resolve_dsn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valida formato real laya_shadow_samples, rotulo ausente e resolucao de DSN."""
    from src.domain.features.schema import LEGACY_TO_SEMANTIC

    ep1 = 1_798_055_160
    indicators = dict.fromkeys(LEGACY_TO_SEMANTIC, 1.0)
    rows = [
        {
            "epoch": ep1,
            "payload": {
                "indicators": indicators,
                "original_scores": [0.55, 0.45],
                "pair": {"call": {"payout": 1.78}, "put": {"payout": 1.78}},
                "entry": [ep1 + 1, 5000.0],
                "exit": [ep1 + 60, 5001.0],
                "latency": 0.4,
                "original": "CALL",
                "signature": "sig-1",
            },
        },
        {
            "epoch": ep1 + 60,
            "payload": {
                "indicators": indicators,
                "original_scores": [0.45, 0.55],
                "pair": {"call": {"payout": 1.78}, "put": {"payout": 1.78}},
                "latency": 0.5,
                "original": "PUT",
            },
        },
    ]
    tables = export_research_dataset._build_tables_from_samples(
        rows, symbol="R_10", feature_version="fv-m1-v1", rubric_version="contract-m1-v1"
    )
    assert tables["labels"][0]["proxy_label"] == "CALL"
    assert tables["labels"][0]["eligible"] is True
    assert tables["labels"][1]["proxy_label"] is None
    assert tables["labels"][1]["eligible"] is False
    assert tables["labels"][1]["ineligible_reason"] == "missing_label"
    assert tables["decisions"][0]["direction"] == "CALL"

    monkeypatch.delenv("AETHER_PG_DSN", raising=False)
    monkeypatch.delenv("AETHER_PG_PASSWORD", raising=False)
    assert (
        export_research_dataset.resolve_timescale_dsn({"dsn": "postgresql://u:p@h:5432/db"})
        == "postgresql://u:p@h:5432/db"
    )
    monkeypatch.setenv("AETHER_PG_DSN", "postgresql://env:pw@localhost:5432/aether")
    assert export_research_dataset.resolve_timescale_dsn(None) == "postgresql://env:pw@localhost:5432/aether"
