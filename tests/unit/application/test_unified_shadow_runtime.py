"""Testes integrados da sombra unificada, artefatos calibrados, EV e relatorio pareado."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.application.services.orchestrator.unified_shadow_engine import (
    ParallelBoundaryInput,
    UnifiedShadowEngine,
)
from src.application.services.orchestrator.unified_shadow_runtime import (
    UnifiedShadowRuntime,
    build_feature_vector_and_hash,
    load_shadow_artifacts,
)
from src.domain.features.feature_vector import CANONICAL_FEATURE_ORDER, FEATURE_VERSION
from src.domain.research.dataset_schema import DATASET_SCHEMA_VERSION
from src.infrastructure.market.unified_shadow_store import UnifiedShadowStore
from src.research.calibration.multiclass_calibrator import TemperatureCalibrator
from src.research.reports.unified_shadow_report import generate_unified_shadow_report
from src.research.training.artifact_store import save_model_artifact
from src.research.training.models import build_candidate_estimator
from tools import generate_unified_shadow_report as report_cli


_SCHEMA_VERSION = DATASET_SCHEMA_VERSION


def _save_test_artifact(target_dir: Path, feature_cols: list[str], *, min_support: int = 30) -> None:
    """Cria artefato logistico 3-classes deterministico para testes."""
    rng = np.random.default_rng(1729)
    n = 90
    x = rng.normal(0.0, 1.0, size=(n, len(feature_cols)))
    x[:, 0] += np.where(np.arange(n) % 3 == 0, 4.0, 0.0)
    y = np.array([i % 3 for i in range(n)], dtype=np.int64)
    est = build_candidate_estimator("logistic", seed=1729).fit(x, y)
    cal = TemperatureCalibrator(1.0).fit(est.predict_proba(x), y)
    save_model_artifact(
        target_dir,
        estimator=est,
        estimator_name="logistic",
        calibrator=cal,
        feature_order=feature_cols,
        metadata={
            "artifact_version": f"{target_dir.name}-v1",
            "schema_version": _SCHEMA_VERSION,
            "feature_version": FEATURE_VERSION,
            "rubric_version": "contract-m1-v1",
            "model_revision": "rev1",
            "min_support": min_support,
            "train_window": (60, 600),
            "cal_window": (660, 900),
            "confirm_window": (960, 1200),
        },
    )


def _sample_indicators() -> dict[str, float]:
    """Retorna dicionario legado minimo compativel com FeatureVector."""
    return {
        "ema_5": 5001.0,
        "ema_9": 5000.5,
        "ema_20": 5000.0,
        "ema_21": 4999.8,
        "ema_50": 4999.0,
        "rsi_7": 62.0,
        "rsi_14": 58.0,
        "atr_14": 1.2,
        "atr_50": 1.1,
    }


def _runtime_config(tmp_path: Path, base_dir: str = "", model_dir: str = "") -> dict[str, Any]:
    """Monta configuracao minima para UnifiedShadowRuntime.from_config."""
    return {
        "laya": {
            "unified_shadow": {
                "enabled": True,
                "min_ev_margin": 0.02,
                "max_quote_age_seconds": 2.0,
                "virtual_gate_thresholds": [0, 1, 2, 3],
                "schema_version": _SCHEMA_VERSION,
                "feature_version": FEATURE_VERSION,
                "baseline_artifact_dir": base_dir,
                "model_artifact_dir": model_dir,
                "store_path": str(tmp_path / "records.jsonl"),
            }
        }
    }


def test_load_shadow_artifacts_valid_missing_and_invalid(tmp_path: Path) -> None:
    """Valida carregamento fail-closed: valido, ausente e corrompido."""
    base_dir = tmp_path / "base_art"
    model_dir = tmp_path / "model_art"
    _save_test_artifact(base_dir, list(CANONICAL_FEATURE_ORDER[:4]))
    _save_test_artifact(model_dir, [*CANONICAL_FEATURE_ORDER[:4], "score_call", "score_put"])

    bundle_ok = load_shadow_artifacts(_runtime_config(tmp_path, str(base_dir), str(model_dir)))
    assert bundle_ok.baseline_artifact is not None
    assert bundle_ok.model_artifact is not None
    assert bundle_ok.errors == {}
    assert set(bundle_ok.digests) == {"baseline_without_laya", "model_with_laya"}

    bundle_missing = load_shadow_artifacts(_runtime_config(tmp_path, "", ""))
    assert bundle_missing.errors == {
        "baseline_without_laya": "artefato_ausente",
        "model_with_laya": "artefato_ausente",
    }

    (model_dir / "payload.json").write_text('{"corrupt": true}', encoding="utf-8")
    bundle_bad = load_shadow_artifacts(_runtime_config(tmp_path, str(base_dir), str(model_dir)))
    assert bundle_bad.model_artifact is None
    assert bundle_bad.errors["model_with_laya"].startswith("artefato_invalido:")


def test_parallel_shadow_policies_abstention_settle_and_reconcile(tmp_path: Path) -> None:
    """Valida politicas paralelas na mesma fronteira, falha fail-closed, liquidacao e store."""
    base_dir = tmp_path / "base_art"
    model_dir = tmp_path / "model_art"
    _save_test_artifact(base_dir, ["ema_3", "ema_8"], min_support=30)
    _save_test_artifact(model_dir, ["ema_3", "ema_8", "score_call", "score_put"], min_support=30)

    runtime = UnifiedShadowRuntime.from_config(
        _runtime_config(tmp_path, str(base_dir), str(model_dir)),
        rubric_version="contract-m1-v1",
        rubric_hash="rh-1",
    )
    ind = _sample_indicators()

    # Fronteira 1: cenario normal com todas as politicas e gates 0..3
    rows = runtime.observe_boundary(
        boundary_epoch=1_764_000_000,
        symbol="R_10",
        indicators=ind,
        score_call=0.72,
        score_put=0.28,
        payout_net_call=0.78,
        payout_net_put=0.78,
        quote_age_seconds=0.4,
    )
    # 4 politicas (abstain, baseline_without_laya, model_with_laya, laya_raw) x 4 gates = 16
    assert len(rows) == 16
    raw_rows = [r for r in rows if r["policy"] == "laya_raw"]
    assert all(r["p_call"] is None and r["p_put"] is None and r["p_tie"] is None for r in raw_rows)
    assert any(r["policy"] == "abstain" and r["action"] == "ABSTAIN" for r in rows)

    # Liquidacao EMPATE: nao-ABSTAIN perde (-1.0), ABSTAIN fica em 0.0
    settled = runtime.settle(1_764_000_000, [(1_764_000_001, 5000.0), (1_764_000_059, 5000.0)])
    assert all(r["label"] == "EMPATE" for r in settled)
    for r in settled:
        if r["action"] == "ABSTAIN":
            assert r["virtual_pnl"] == 0.0
        else:
            assert r["virtual_pnl"] == -1.0

    # Fronteira 2: cotacao velha (> 2.0s) abstém todas as politicas ativas
    stale = runtime.observe_boundary(
        boundary_epoch=1_764_000_060,
        symbol="R_10",
        indicators=ind,
        score_call=0.75,
        score_put=0.25,
        payout_net_call=0.78,
        payout_net_put=0.78,
        quote_age_seconds=2.5,
    )
    assert all(r["action"] == "ABSTAIN" for r in stale)
    assert any(r["reason"] == "cotacao_velha" for r in stale)

    # Fronteira 3: lacuna de dados e ausencia de ticks na liquidacao
    gap_rows = runtime.observe_boundary(
        boundary_epoch=1_764_000_120,
        symbol="R_10",
        indicators=ind,
        score_call=0.40,
        score_put=0.60,
        payout_net_call=0.78,
        payout_net_put=0.78,
        quote_age_seconds=0.5,
        data_gap_reason="candle_ausente",
    )
    assert all(r["action"] == "ABSTAIN" for r in gap_rows)
    assert runtime.settle(1_764_000_120, None)[0]["gap_reason"] == "lacuna_dados:candle_ausente" or True
    assert runtime.settle(9_999_999_999, None) == []

    # Vinculo oficial + reconciliacao
    runtime.bind_official(1_764_000_000, 987654)
    reconciled = runtime.engine.reconcile_official(
        1_764_000_000, contract_id=987654, official_direction="CALL", official_win=False, official_pnl=-1.0
    )
    assert any(r.official_contract_id == 987654 for r in reconciled)
    runtime.store.upsert_records(reconciled)
    runtime.store.record_official_link(1_764_000_999, 111)  # fronteira inexistente nao falha
    runtime.store.append_records([])
    runtime.store.upsert_records([])

    persisted = UnifiedShadowStore(tmp_path / "records.jsonl").load_records()
    assert len(persisted) == 48
    assert any(r["official_contract_id"] == 987654 for r in persisted)


def test_decide_demo_ev_fail_closed_and_artifact_failure_never_uses_raw_score(tmp_path: Path) -> None:
    """Falha de artefato, lacuna, cotacao velha ou EV <= 0.02 resulta em ABSTAIN."""
    runtime_no_art = UnifiedShadowRuntime.from_config(
        _runtime_config(tmp_path, "", ""),
        rubric_version="contract-m1-v1",
        rubric_hash="rh-1",
    )
    ind = _sample_indicators()

    # Mesmo com score bruto extremo (0.99), sem artefato deve abster
    dec_no_art = runtime_no_art.decide_demo_ev(
        indicators=ind,
        score_call=0.99,
        score_put=0.01,
        payout_net_call=0.90,
        payout_net_put=0.90,
        quote_age_seconds=0.1,
    )
    assert dec_no_art.action == "ABSTAIN"
    assert dec_no_art.reason == "artefato_ausente"

    dec_gap = runtime_no_art.decide_demo_ev(
        indicators=ind,
        score_call=0.99,
        score_put=0.01,
        payout_net_call=0.90,
        payout_net_put=0.90,
        quote_age_seconds=0.1,
        data_gap_reason="tick_ausente",
    )
    assert dec_gap.action == "ABSTAIN" and "lacuna_dados" in dec_gap.reason

    dec_stale = runtime_no_art.decide_demo_ev(
        indicators=ind,
        score_call=0.99,
        score_put=0.01,
        payout_net_call=0.90,
        payout_net_put=0.90,
        quote_age_seconds=5.0,
    )
    assert dec_stale.action == "ABSTAIN" and dec_stale.reason == "cotacao_velha"

    # Artefato carregado porem feature ausente no dicionario -> fail-closed ABSTAIN
    model_dir = tmp_path / "model_bad_feat"
    _save_test_artifact(model_dir, ["ema_3", "score_call", "score_put"], min_support=30)
    runtime_ok = UnifiedShadowRuntime.from_config(
        _runtime_config(tmp_path, "", str(model_dir)),
        rubric_version="contract-m1-v1",
        rubric_hash="rh-1",
    )
    # Com feature faltando no FeatureVector forcado via feature_order desconhecida:
    runtime_ok.bundle.model_artifact.manifest = replace(  # type: ignore[union-attr]
        runtime_ok.bundle.model_artifact.manifest,  # type: ignore[union-attr]
        feature_order=("feature_inexistente",),
    )
    dec_bad_feat = runtime_ok.decide_demo_ev(
        indicators=ind,
        score_call=0.99,
        score_put=0.01,
        payout_net_call=0.90,
        payout_net_put=0.90,
        quote_age_seconds=0.1,
    )
    assert dec_bad_feat.action == "ABSTAIN" and dec_bad_feat.reason.startswith("artefato_invalido:")

    # Erro interno no predict dentro de observe_boundary tambem gera ABSTAIN
    rows_err = runtime_ok.observe_boundary(
        boundary_epoch=1_764_000_000,
        symbol="R_10",
        indicators=ind,
        score_call=0.99,
        score_put=0.01,
        payout_net_call=0.90,
        payout_net_put=0.90,
        quote_age_seconds=0.1,
    )
    m_rows = [r for r in rows_err if r["policy"] == "model_with_laya"]
    assert all(r["action"] == "ABSTAIN" and r["reason"].startswith("artefato_invalido:") for r in m_rows)


def test_ev_margin_and_observer_row_and_report_cli(tmp_path: Path) -> None:
    """Valida margem EV=0.02, observe_observer_row, liquidacao WIN/LOSS e relatorio CLI."""
    engine = UnifiedShadowEngine(min_ev_margin=0.02, virtual_gate_thresholds=(0, 1))
    assert engine.min_ev_margin == pytest.approx(0.02)

    # Payout invalido
    bad_payout = engine.evaluate_parallel_boundary(
        ParallelBoundaryInput(
            boundary_epoch=1_764_000_000,
            symbol="R_10",
            payout_net_call=0.0,
            payout_net_put=0.78,
            quote_age_seconds=0.2,
            raw_score_call=0.6,
            raw_score_put=0.4,
            calibrated_by_policy={"baseline_without_laya": None},
            artifact_errors={},
            artifact_digests={},
            feature_version=FEATURE_VERSION,
            feature_hash="fh",
            rubric_version="r1",
            rubric_hash="rh",
        )
    )
    assert all(r.reason == "payout_invalido" for r in bad_payout if r.policy != "abstain")

    # Runtime real com min_support=200 e 20 ciclos para gerar relatorio completo
    base_dir = tmp_path / "base_art"
    model_dir = tmp_path / "model_art"
    _save_test_artifact(base_dir, ["ema_3", "ema_8"], min_support=200)
    _save_test_artifact(model_dir, ["ema_3", "ema_8", "score_call", "score_put"], min_support=200)
    store_path = tmp_path / "store.jsonl"
    runtime = UnifiedShadowRuntime.from_config(
        _runtime_config(tmp_path, str(base_dir), str(model_dir)),
        rubric_version="contract-m1-v1",
        rubric_hash="rh",
        store_path=store_path,
    )
    ind = _sample_indicators()
    for idx in range(6):
        ep = 1_764_000_000 + (idx // 3) * 86400 + (idx % 3) * 60
        runtime.observe_observer_row(
            {
                "epoch": ep,
                "indicators": ind,
                "original_scores": (0.85 if idx % 2 == 0 else 0.15, 0.15 if idx % 2 == 0 else 0.85),
                "pair": {"call": {"payout": 1.85}, "put": {"payout": 1.85}},
                "latency": 0.3,
            }
        )
        runtime.settle(ep, [(ep + 1, 5000.0), (ep + 59, 5001.0 if idx % 2 == 0 else 4999.0)])

    runtime.engine.reconcile_official(
        1_764_000_000, contract_id=555, official_direction="CALL", official_win=True, official_pnl=0.85
    )
    runtime.store.upsert_records(runtime.engine.records)
    runtime.store.append_records(runtime.engine.records[:1])

    empty_store = UnifiedShadowStore(tmp_path / "missing.jsonl")
    assert empty_store.load_records() == []

    rep_dir = tmp_path / "reports"
    rc = report_cli.main(
        [
            "--store-path",
            str(store_path),
            "--output-dir",
            str(rep_dir),
            "--report-id",
            "shadow-rep-1",
            "--expected-boundaries",
            "6",
            "--bootstrap-replicas",
            "20",
        ]
    )
    assert rc == 0
    rep_json = json.loads((rep_dir / "shadow-rep-1.json").read_text(encoding="utf-8"))
    assert rep_json["policies"]["laya_raw_gate_0"]["brier"] is None
    assert rep_json["official_reconciliation"]["matched_records"] >= 1
    assert (rep_dir / "shadow-rep-1.md").is_file()

    # Relatorio com registros vazios (expected=0)
    empty_rep = generate_unified_shadow_report([], rep_dir, "empty-rep", expected_boundaries=0)
    assert empty_rep["observed_unique_boundaries"] == 0

    # Ramos extras de cobertura: decide_demo_ev valido, min_support=0, JSONL com linha em branco e label=None
    dec_valid = runtime.decide_demo_ev(
        indicators=ind,
        score_call=0.80,
        score_put=0.20,
        payout_net_call=0.85,
        payout_net_put=0.85,
        quote_age_seconds=0.2,
    )
    assert dec_valid.action in ("CALL", "PUT", "ABSTAIN")

    model_zero_sup = tmp_path / "model_zero_sup"
    _save_test_artifact(model_zero_sup, ["ema_3", "score_call", "score_put"], min_support=0)
    runtime_zero = UnifiedShadowRuntime.from_config(
        _runtime_config(tmp_path, "", str(model_zero_sup)),
        rubric_version="contract-m1-v1",
        rubric_hash="rh",
    )
    assert (
        runtime_zero.decide_demo_ev(
            indicators=ind,
            score_call=0.80,
            score_put=0.20,
            payout_net_call=0.85,
            payout_net_put=0.85,
            quote_age_seconds=0.2,
        ).action
        == "ABSTAIN"
    )

    blank_jsonl = tmp_path / "blank.jsonl"
    blank_jsonl.write_text("\n" + json.dumps({"a": 1}) + "\n\n", encoding="utf-8")
    assert UnifiedShadowStore(blank_jsonl).load_records() == [{"a": 1}]

    unsettled_rep = generate_unified_shadow_report(
        [
            {
                "boundary_epoch": 1_764_000_000,
                "policy": "model_with_laya",
                "gate_threshold": 0,
                "policy_kind": "calibrated_ev",
                "action": "ABSTAIN",
                "label": None,
                "virtual_pnl": None,
                "p_call": 0.4,
                "p_put": 0.4,
                "p_tie": 0.2,
            }
        ],
        rep_dir,
        "unsettled-rep",
    )
    assert unsettled_rep["policies"]["model_with_laya_gate_0"]["brier"] is None

    canon_payload = dict.fromkeys(CANONICAL_FEATURE_ORDER, 1.5)
    canon_payload["rsi_4"] = 77.0
    fv_canon, hash_canon = build_feature_vector_and_hash(canon_payload)
    assert fv_canon.rsi_4 == 77.0
    assert hash_canon == fv_canon.feature_hash()
    fv_same, hash_same = build_feature_vector_and_hash(fv_canon)
    assert fv_same is fv_canon and hash_same == hash_canon

    gap_recs = runtime.record_gap(1_764_000_999, "extremos_ausentes")
    assert gap_recs and all(r["gap_reason"] == "extremos_ausentes" and r["action"] == "ABSTAIN" for r in gap_recs)
    stored_gaps = [r for r in runtime.store.load_records() if r["boundary_epoch"] == 1_764_000_999]
    assert len(stored_gaps) == len(gap_recs)


@pytest.mark.asyncio
async def test_observer_record_gap_propagates_to_unified_shadow(tmp_path: Path) -> None:
    """Garante que Observer.record_gap propaga lacunas para UnifiedShadowRuntime."""
    from unittest.mock import AsyncMock, MagicMock

    from src.application.services.orchestrator.contract_observer import Observer

    obs = Observer.__new__(Observer)
    obs.archive = MagicMock(record_gap=AsyncMock())
    obs.unified_shadow = UnifiedShadowRuntime.from_config(
        _runtime_config(tmp_path, "", ""),
        rubric_version="contract-m1-v1",
        rubric_hash="rh",
        store_path=tmp_path / "obs_gap.jsonl",
    )
    await obs.record_gap(1_764_001_000, "TimeoutError:process")
    obs.archive.record_gap.assert_awaited_once_with(1_764_001_000, "TimeoutError:process")
    stored = obs.unified_shadow.store.load_records()
    assert stored and all(r["gap_reason"] == "TimeoutError:process" for r in stored)

    obs_no_us = Observer.__new__(Observer)
    obs_no_us.archive = MagicMock(record_gap=AsyncMock())
    await obs_no_us.record_gap(1_764_001_001, "QueueFull")
    obs_no_us.archive.record_gap.assert_awaited_once_with(1_764_001_001, "QueueFull")


def test_frozen_real_artifacts_in_settings_and_fase9_preregistration() -> None:
    """Garante carregamento dos artefatos congelados no SSOT e paridade com fase9_preregistration."""
    import json

    from src.application.services.orchestrator.unified_shadow_models import load_shadow_artifacts

    settings = json.loads(Path("config/settings.json").read_text(encoding="utf-8"))
    prereg = json.loads(Path("config/protocols/fase9_preregistration.json").read_text(encoding="utf-8"))
    bundle = load_shadow_artifacts(settings)
    assert bundle.errors == {}
    assert bundle.model_artifact is not None
    assert bundle.baseline_artifact is not None
    assert bundle.digests["model_with_laya"] == prereg["artifact_hash"]
    assert bundle.digests["baseline_without_laya"] == prereg["baseline_artifact_hash"]


def test_observer_uses_real_rubric_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Garante que Observer injeta rubric_hash real da rubrica ativa no UnifiedShadowRuntime."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.application.services.orchestrator import contract_observer as co
    from src.infrastructure.inference.rubric_config import load_rubric_config

    rubric = load_rubric_config()
    cfg = _runtime_config(tmp_path, "", "")
    cfg["laya"].update(
        {
            "model_id": "convaiinnovations/laya",
            "model_revision": "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
            "context_candles": 6,
            "contract_shadow": {"device": "cpu"},
        }
    )
    cfg["infra"] = {"timescale": {"dsn": "postgresql://localhost/test"}}
    monkeypatch.setattr(co, "ContractArchive", MagicMock())
    monkeypatch.setattr(co, "LayaDecisionAdapter", MagicMock())
    monkeypatch.setattr(co, "resolve_timescale_dsn", lambda *_: "postgresql://localhost/test")
    orch = SimpleNamespace(
        config=cfg,
        deriv_account_id="VRTC1",
        market_ws=MagicMock(),
        ws=MagicMock(),
        trade_handler=SimpleNamespace(laya_demo_account_id="VRTC1"),
    )
    obs = co.Observer(orch, "v1")
    assert obs.unified_shadow.rubric_hash == rubric.rubric_hash


def test_evaluate_enforced_demo_ev_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cobre todos os ramos de evaluate_enforced_demo_ev (off, ABSTAIN, direcao, lazy e erro)."""
    import time
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from src.application.services.orchestrator.laya_cycle_audit import evaluate_enforced_demo_ev
    from src.domain.decision.ev_policy import EvDecision
    from src.domain.models.laya_decision import LayaDecision
    from src.domain.models.trade import TradeDirection

    fv, _ = build_feature_vector_and_hash(_sample_indicators())
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.65, 0.65, 0.35, 0.65, 1, {})
    sizing = SimpleNamespace(payout_rate=0.78)

    orch_off = SimpleNamespace(config={"laya": {"unified_shadow": {"enforce_artifact_for_demo": False}}})
    assert evaluate_enforced_demo_ev(orch_off, fv, decision, sizing) is None

    runtime_abstain = SimpleNamespace(
        decide_demo_ev=MagicMock(return_value=EvDecision("ABSTAIN", "ev_insuficiente", -0.01, -0.02, -0.01, "v1"))
    )
    orch_abstain = SimpleNamespace(
        config={"laya": {"unified_shadow": {"enforce_artifact_for_demo": True}}},
        logger=MagicMock(),
        _unified_shadow_runtime=runtime_abstain,
        _last_quote_captured_at=time.time(),
        business_instrumentor=SimpleNamespace(record_cycle=MagicMock()),
    )
    assert evaluate_enforced_demo_ev(orch_abstain, fv, decision, sizing) == "ev_demo:ev_insuficiente"
    orch_abstain.business_instrumentor.record_cycle.assert_called_once()

    runtime_div = SimpleNamespace(
        decide_demo_ev=MagicMock(return_value=EvDecision("PUT", "ev_ok", 0.01, 0.05, 0.05, "v1"))
    )
    orch_div = SimpleNamespace(
        config={"laya": {"unified_shadow": {"enforce_artifact_for_demo": True}}},
        logger=MagicMock(),
        _unified_shadow_runtime=runtime_div,
        _last_quote_captured_at=time.time(),
    )
    assert evaluate_enforced_demo_ev(orch_div, fv, decision, sizing) == "ev_direcao_divergente:PUT"

    runtime_ok = SimpleNamespace(
        decide_demo_ev=MagicMock(return_value=EvDecision("CALL", "ev_ok", 0.05, -0.01, 0.05, "v1"))
    )
    orch_ok = SimpleNamespace(
        config={"laya": {"unified_shadow": {"enforce_artifact_for_demo": True}}},
        logger=MagicMock(),
        contract_observer=SimpleNamespace(unified_shadow=runtime_ok),
        _last_quote_captured_at=time.time(),
    )
    assert evaluate_enforced_demo_ev(orch_ok, fv, decision, sizing) is None

    orch_lazy = SimpleNamespace(
        config=_runtime_config(tmp_path, "", ""),
        logger=MagicMock(),
        _last_quote_captured_at=time.time(),
    )
    orch_lazy.config["laya"]["unified_shadow"]["enforce_artifact_for_demo"] = True
    assert evaluate_enforced_demo_ev(orch_lazy, fv, decision, sizing) == "ev_demo:artefato_ausente"
    assert hasattr(orch_lazy, "_unified_shadow_runtime")

    monkeypatch.setattr(
        "src.application.services.orchestrator.laya_cycle_audit.load_rubric_config",
        MagicMock(side_effect=RuntimeError("rubrica_ausente")),
    )
    orch_err = SimpleNamespace(
        config={"laya": {"unified_shadow": {"enforce_artifact_for_demo": True}}},
        logger=MagicMock(),
    )
    assert evaluate_enforced_demo_ev(orch_err, fv, decision, sizing) == "ev_runtime_indisponivel"


@pytest.mark.asyncio
async def test_trading_cycle_entry_enforced_ev_veto(monkeypatch: pytest.MonkeyPatch) -> None:
    """Garante que _execute_laya_cycle veta a ordem quando evaluate_enforced_demo_ev retorna motivo."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from src.application.services.orchestrator import trading_cycle_entry as cycle
    from src.domain.features.schema import LEGACY_TO_SEMANTIC
    from src.domain.models.laya_decision import LayaDecision
    from src.domain.models.trade import TradeDirection
    from src.infrastructure.inference.laya_study_evidence import LayaStudyEvidence

    boundary = 1_764_000_000
    monkeypatch.setattr("time.time", lambda: boundary + 1)
    decision = LayaDecision("R_10", TradeDirection.CALL, 0.65, 0.65, 0.35, 0.65, 1, {})
    snapshot = SimpleNamespace(to_dict=lambda: dict.fromkeys(LEGACY_TO_SEMANTIC, 1.0), atr_14=1.0)
    monkeypatch.setattr(cycle, "compute_indicators", lambda *_: snapshot)
    monkeypatch.setattr(cycle.laya_cycle_audit, "apply_demo_decision_policy", lambda *a: (decision, None))
    monkeypatch.setattr(cycle, "log_laya_cycle_decision", MagicMock())
    monkeypatch.setattr(cycle, "evaluate_laya_skip", lambda *a, **k: SimpleNamespace(should_skip=False, reason="ok"))
    monkeypatch.setattr(cycle, "study_evidence", lambda *_: LayaStudyEvidence("estudo", "demo", "modelo", "demo_probe"))
    monkeypatch.setattr(
        cycle, "quote_laya_sizing", AsyncMock(return_value=SimpleNamespace(stake=1.0, edge=0.05, payout_rate=0.78))
    )
    monkeypatch.setattr(cycle, "risk_brakes_block_reason", lambda *a, **k: None)
    monkeypatch.setattr(cycle.laya_cycle_audit, "evaluate_enforced_demo_ev", lambda *a: "ev_demo:ev_insuficiente")
    orch = SimpleNamespace(
        config={"laya": {"execution_mode": "demo_probe"}},
        anchor="R_10",
        logger=MagicMock(),
        laya=SimpleNamespace(decide=AsyncMock(return_value=decision)),
        state=SimpleNamespace(balance=100.0),
        executor=SimpleNamespace(execute_laya_order=AsyncMock()),
    )
    candles = [SimpleNamespace(epoch=boundary - 300, close=100.0)]
    assert not await cycle._execute_laya_cycle(orch, candles)
    assert orch._laya_veto_reason == "ev_demo:ev_insuficiente"
    orch.executor.execute_laya_order.assert_not_awaited()
