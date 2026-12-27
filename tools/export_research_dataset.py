"""CLI para exportacao de janelas do TimescaleDB para snapshots Parquet imutaveis (Fase 2)."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

import asyncpg

from src.domain.features.feature_vector import FeatureSchemaError, FeatureVector
from src.domain.features.schema import CANONICAL_FEATURE_ORDER
from src.domain.research.dataset_manifest import contract_label_from_ticks
from src.domain.research.dataset_schema import (
    DATASET_SCHEMA_VERSION,
    calendar_expected_boundaries,
    compute_boundary_accounting,
)
from src.research.datasets.parquet_exporter import write_dataset_snapshot
from src.research.datasets.quality_report import build_dataset_quality_report, write_quality_report
from src.shared.settings_io import resolve_timescale_dsn


def _opt_float(payload: Mapping[str, Any], key: str) -> float | None:
    """Extrai float opcional preservando None explicito quando ausente."""
    val = payload.get(key)
    return None if val is None else float(val)


def _opt_int(payload: Mapping[str, Any], key: str) -> int | None:
    """Extrai inteiro opcional preservando None explicito quando ausente."""
    val = payload.get(key)
    return None if val is None else int(val)


def _extract_canonical_features(
    payload: Mapping[str, Any],
    *,
    epoch: int,
) -> tuple[dict[str, float | None], str | None, bool, str]:
    """Extrai as 48 features canonicas ou marca linha como inelegivel sem preencher zeros."""
    raw_feats = payload.get("features") if isinstance(payload.get("features"), Mapping) else payload.get("indicators")
    eligible = bool(payload.get("eligible", True))
    ineligible_reason = str(payload.get("ineligible_reason") or "")
    if not isinstance(raw_feats, Mapping) or not raw_feats:
        return dict.fromkeys(CANONICAL_FEATURE_ORDER, None), None, False, ineligible_reason or "missing_features"
    try:
        fv = FeatureVector.from_canonical_or_legacy(
            raw_feats,
            strict_canonical=True,
            strict_legacy=True,
            boundary_epoch=epoch,
            feature_timestamp_epoch=float(epoch),
        )
    except FeatureSchemaError:
        return dict.fromkeys(CANONICAL_FEATURE_ORDER, None), None, False, ineligible_reason or "invalid_features"
    return dict(fv.to_canonical_dict()), fv.feature_hash(), eligible, ineligible_reason


def _extract_quote_fields(payload: Mapping[str, Any], *, epoch: int) -> dict[str, Any]:
    """Extrai campos de cotacao do payload direto ou do par bruto de shadow."""
    pair = payload.get("pair")
    if isinstance(pair, Mapping) and isinstance(pair.get("call"), Mapping) and isinstance(pair.get("put"), Mapping):
        call_q, put_q = pair["call"], pair["put"]
        p_call = float(call_q["payout"]) - 1.0 if call_q.get("payout") is not None else None
        p_put = float(put_q["payout"]) - 1.0 if put_q.get("payout") is not None else None
        lat = _opt_float(payload, "latency")
        return {
            "quote_requested_at_epoch": float(epoch),
            "quote_captured_at_epoch": (float(epoch) + lat) if lat is not None else float(epoch),
            "payout_net_call": p_call,
            "payout_net_put": p_put,
            "ask_call": float(call_q["ask"]) if call_q.get("ask") is not None else None,
            "ask_put": float(put_q["ask"]) if put_q.get("ask") is not None else None,
            "spot_call": float(call_q["spot"]) if call_q.get("spot") is not None else None,
            "spot_put": float(put_q["spot"]) if put_q.get("spot") is not None else None,
            "quote_valid": p_call is not None and p_put is not None and p_call > 0.0 and p_put > 0.0,
        }
    p_call = _opt_float(payload, "payout_net_call")
    p_put = _opt_float(payload, "payout_net_put")
    return {
        "quote_requested_at_epoch": _opt_float(payload, "quote_requested_at_epoch"),
        "quote_captured_at_epoch": _opt_float(payload, "quote_captured_at_epoch"),
        "payout_net_call": p_call,
        "payout_net_put": p_put,
        "ask_call": _opt_float(payload, "ask_call"),
        "ask_put": _opt_float(payload, "ask_put"),
        "spot_call": _opt_float(payload, "spot_call"),
        "spot_put": _opt_float(payload, "spot_put"),
        "quote_valid": bool(payload.get("quote_valid", False)) and p_call is not None and p_put is not None,
    }


def _extract_tick_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extrai ticks de entrada/saida do payload direto ou de pares [epoch, price]."""
    entry_raw, exit_raw = payload.get("entry"), payload.get("exit")
    if (
        isinstance(entry_raw, (list, tuple))
        and len(entry_raw) >= 2
        and isinstance(exit_raw, (list, tuple))
        and len(exit_raw) >= 2
    ):
        e_ep, e_px = int(entry_raw[0]), float(entry_raw[1])
        x_ep, x_px = int(exit_raw[0]), float(exit_raw[1])
        return {
            "entry_tick_epoch": e_ep,
            "entry_tick": e_px,
            "exit_tick_epoch": x_ep,
            "exit_tick": x_px,
            "ticks_complete": e_px > 0.0 and x_px > 0.0,
        }
    entry_tick = _opt_float(payload, "entry_tick")
    exit_tick = _opt_float(payload, "exit_tick")
    return {
        "entry_tick_epoch": _opt_int(payload, "entry_tick_epoch"),
        "entry_tick": entry_tick,
        "exit_tick_epoch": _opt_int(payload, "exit_tick_epoch"),
        "exit_tick": exit_tick,
        "ticks_complete": bool(payload.get("ticks_complete", False))
        and entry_tick is not None
        and exit_tick is not None,
    }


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
        feat_cols, computed_hash, eligible, ineligible_reason = _extract_canonical_features(payload, epoch=ep)
        quote_fields = _extract_quote_fields(payload, epoch=ep)
        tick_fields = _extract_tick_fields(payload)
        orig_scores = payload.get("original_scores")
        sc_call = _opt_float(payload, "score_call")
        sc_put = _opt_float(payload, "score_put")
        if sc_call is None and isinstance(orig_scores, (list, tuple)) and len(orig_scores) >= 2:
            sc_call, sc_put = float(orig_scores[0]), float(orig_scores[1])
        proxy_lbl = payload.get("proxy_label")
        if proxy_lbl is None and tick_fields["ticks_complete"]:
            proxy_lbl = contract_label_from_ticks(float(tick_fields["entry_tick"]), float(tick_fields["exit_tick"]))
        if proxy_lbl is None and payload.get("official_label") is None:
            eligible = False
            ineligible_reason = ineligible_reason or "missing_label"
        decisions.append(
            {
                "boundary_epoch": ep,
                "symbol": symbol,
                "feature_version": str(payload.get("feature_version") or feature_version),
                "feature_hash": str(payload.get("feature_hash") or computed_hash or ""),
                "rubric_version": str(payload.get("rubric_version") or rubric_version),
                "rubric_hash": str(payload.get("rubric_hash") or ""),
                "narrative_hash": str(
                    payload.get("narrative_hash") or payload.get("signal_signature") or payload.get("signature") or ""
                ),
                "score_call": sc_call,
                "score_put": sc_put,
                "direction": str(payload.get("direction") or payload.get("original") or "ABSTAIN"),
                "decision_reason": str(payload.get("decision_reason") or ("ok" if eligible else ineligible_reason)),
                "eligible": eligible,
                **feat_cols,
            }
        )
        quotes.append({"boundary_epoch": ep, "symbol": symbol, **quote_fields})
        ticks_rows.append({"boundary_epoch": ep, "symbol": symbol, **tick_fields})
        labels.append(
            {
                "boundary_epoch": ep,
                "symbol": symbol,
                "proxy_label": proxy_lbl,
                "official_label": payload.get("official_label"),
                "tie_rule": "tie_loses_both_sides",
                "eligible": eligible,
                "ineligible_reason": ineligible_reason,
            }
        )
        executions.append(
            {
                "boundary_epoch": ep,
                "symbol": symbol,
                "contract_id": payload.get("contract_id"),
                "action": str(payload.get("action") or "ABSTAIN"),
                "stake": _opt_float(payload, "stake"),
                "payout": _opt_float(payload, "payout"),
                "settled": bool(payload.get("settled", False)),
                "pnl": _opt_float(payload, "pnl"),
                "slippage_atr": _opt_float(payload, "slippage_atr"),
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
            "SELECT epoch, payload FROM laya_shadow_samples "
            "WHERE epoch >= $1 AND epoch <= $2 AND COALESCE(done, true) ORDER BY epoch",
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
        allow_duplicates=False,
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
    dsn = resolve_timescale_dsn((cfg.get("infra") or {}).get("timescale") or {})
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
