"""Pipeline offline executavel: split com purga, calibracao, ablacao e artefato (Fase 4)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.domain.decision.ev_policy import decide_by_conservative_ev
from src.domain.features.feature_vector import CANONICAL_FEATURE_ORDER, FEATURE_FAMILIES
from src.research.calibration.block_bootstrap import paired_day_block_bootstrap
from src.research.calibration.multiclass_calibrator import (
    TemperatureCalibrator,
    build_calibrated_probabilities,
    summarize_calibration,
)
from src.research.reports.experiment_report import write_experiment_report
from src.research.training.artifact_store import _align_three_class_probs
from src.research.training.baselines import Action, ContractLabel, evaluate_policy_actions, per_cycle_returns
from src.research.training.models import build_candidate_estimator
from src.research.training.offline_pipeline_helpers import (
    build_pipeline_details_payload,
    evaluate_standard_baselines,
    evaluate_virtual_gates,
    load_joined_dataset,
    save_and_verify_artifact,
)
from src.research.training.temporal_split import TemporalSplit, split_temporal_purged


_LABEL_TO_INT: dict[str, int] = {"CALL": 0, "PUT": 1, "EMPATE": 2}


def _fit_and_evaluate_subset(
    *,
    name: str,
    estimator_name: str,
    x_all: np.ndarray,
    col_indices: list[int],
    y_all: np.ndarray,
    labels_confirm: list[ContractLabel],
    payouts_call_confirm: list[float],
    payouts_put_confirm: list[float],
    split: TemporalSplit,
    seed: int,
    min_support: int,
    artifact_version: str,
) -> dict[str, Any]:
    """Treina em train, calibra em cal e avalia em confirm sem vazamento."""
    x_sub = x_all[:, col_indices]
    est = build_candidate_estimator(estimator_name, seed=seed)
    est.fit(x_sub[split.train_idx], y_all[split.train_idx])
    classes = tuple(int(c) for c in est.classes_)
    raw_cal = _align_three_class_probs(np.asarray(est.predict_proba(x_sub[split.cal_idx])), classes)
    calibrator = TemperatureCalibrator().fit(raw_cal, y_all[split.cal_idx])
    cal_summary = summarize_calibration(calibrator, raw_cal, y_all[split.cal_idx])

    raw_conf = _align_three_class_probs(np.asarray(est.predict_proba(x_sub[split.confirm_idx])), classes)
    cal_conf = calibrator.transform(raw_conf)
    cal_objs = build_calibrated_probabilities(
        cal_conf,
        artifact_version=artifact_version,
        support=len(split.cal_idx),
        min_support=min_support,
    )
    actions: list[Action] = [
        decide_by_conservative_ev(obj, payout_call=pc, payout_put=pp).action
        for obj, pc, pp in zip(cal_objs, payouts_call_confirm, payouts_put_confirm, strict=True)
    ]
    evaluation = evaluate_policy_actions(
        name,
        actions,
        labels_confirm,
        payouts_call_confirm,
        payout_put_rates=payouts_put_confirm,
    )
    return {
        "name": name,
        "estimator_name": estimator_name,
        "estimator": est,
        "calibrator": calibrator,
        "col_indices": col_indices,
        "cal_summary": cal_summary,
        "cal_probs_confirm": cal_conf,
        "actions": actions,
        "evaluation": evaluation,
    }


def run_offline_pipeline(
    snapshot_dir: Path,
    experiment_id: str,
    output_dir: Path,
    *,
    seed: int = 1729,
    min_support: int = 10,
    bootstrap_replicas: int = 500,
) -> dict[str, Any]:
    """Executa pipeline offline completo com split purgado, calibracao, ablacao e artefatos."""
    manifest_raw = json.loads((snapshot_dir / "manifests" / f"{experiment_id}.json").read_text(encoding="utf-8"))
    bundle = load_joined_dataset(snapshot_dir)
    df = bundle.df
    epochs = [int(v) for v in df["boundary_epoch"].to_list()]
    split = split_temporal_purged(epochs)

    feature_cols = [col for col in CANONICAL_FEATURE_ORDER if col in df.columns]
    if not feature_cols:
        raise ValueError("Nenhuma feature canonica encontrada na tabela decisions")
    all_cols = [*feature_cols, "score_call", "score_put"]
    x_all = df.select(all_cols).to_numpy().astype(np.float64)

    raw_labels = [
        str(off if off is not None else prx)
        for off, prx in zip(df["official_label"].to_list(), df["proxy_label"].to_list(), strict=True)
    ]
    y_all = np.asarray([_LABEL_TO_INT[lbl] for lbl in raw_labels], dtype=np.int64)

    confirm_labels: list[ContractLabel] = [raw_labels[i] for i in split.confirm_idx]  # type: ignore[misc]
    payout_calls = [max(0.01, float(v)) for v in df["payout_net_call"].to_list()]
    payout_puts = [max(0.01, float(v)) for v in df["payout_net_put"].to_list()]
    confirm_payouts_call = [payout_calls[i] for i in split.confirm_idx]
    confirm_payouts_put = [payout_puts[i] for i in split.confirm_idx]
    confirm_epochs = [epochs[i] for i in split.confirm_idx]
    confirm_days = [datetime.fromtimestamp(ep, tz=UTC).strftime("%Y-%m-%d") for ep in confirm_epochs]
    closes = [float(v) for v in df["close"].to_list()] if "close" in df.columns else [0.0] * len(epochs)
    prev_rets = [closes[i] - closes[i - 1] if i > 0 else 0.0 for i in split.confirm_idx]
    sc_calls = [float(df["score_call"][int(i)]) for i in split.confirm_idx]
    sc_puts = [float(df["score_put"][int(i)]) for i in split.confirm_idx]

    baseline_evals = evaluate_standard_baselines(
        confirm_labels=confirm_labels,
        confirm_payouts_call=confirm_payouts_call,
        confirm_payouts_put=confirm_payouts_put,
        prev_rets=prev_rets,
        sc_calls=sc_calls,
        sc_puts=sc_puts,
    )
    ind_idx = list(range(len(feature_cols)))
    laya_idx = [len(feature_cols), len(feature_cols) + 1]
    both_idx = [*ind_idx, *laya_idx]
    artifact_ver = f"{experiment_id}-champion"

    def _eval_subset(name: str, est_name: str, cols: list[int]) -> dict[str, Any]:
        """Treina e avalia um subconjunto de features sobre o split purgado."""
        return _fit_and_evaluate_subset(
            name=name,
            estimator_name=est_name,
            x_all=x_all,
            col_indices=cols,
            y_all=y_all,
            labels_confirm=confirm_labels,
            payouts_call_confirm=confirm_payouts_call,
            payouts_put_confirm=confirm_payouts_put,
            split=split,
            seed=seed,
            min_support=min_support,
            artifact_version=artifact_ver,
        )

    candidates_without = [_eval_subset(f"{e}_without_laya", e, ind_idx) for e in ("logistic", "naive_bayes", "gbm")]
    candidates_with = [_eval_subset(f"{e}_with_laya", e, both_idx) for e in ("logistic", "naive_bayes", "gbm")]
    best_without = min(candidates_without, key=lambda c: c["cal_summary"].log_loss_after)
    best_with = min(candidates_with, key=lambda c: c["cal_summary"].log_loss_after)
    champion = (
        best_with
        if best_with["cal_summary"].log_loss_after <= best_without["cal_summary"].log_loss_after
        else best_without
    )

    ablation_specs: list[tuple[str, list[int]]] = [("laya_only", laya_idx)]
    col_pos = {col: idx for idx, col in enumerate(feature_cols)}
    micro_idx = [col_pos[c] for c in FEATURE_FAMILIES["microstructure"] if c in col_pos]
    if micro_idx:
        ablation_specs.append(("microstructure_only", micro_idx))
    for fam_name, fam_cols in FEATURE_FAMILIES.items():
        fam_idx = [col_pos[c] for c in fam_cols if c in col_pos]
        if fam_idx:
            ablation_specs.append((f"family_{fam_name}", fam_idx))
            ablation_specs.append((f"leave_out_{fam_name}", [i for i in both_idx if i not in fam_idx]))
    ablation_evals = [_eval_subset(abl_name, "logistic", abl_idx)["evaluation"] for abl_name, abl_idx in ablation_specs]

    gate_evals = evaluate_virtual_gates(
        champion,
        confirm_labels=confirm_labels,
        confirm_payouts_call=confirm_payouts_call,
        confirm_payouts_put=confirm_payouts_put,
    )
    champ_returns = per_cycle_returns(
        champion["actions"], confirm_labels, confirm_payouts_call, payout_put_rates=confirm_payouts_put
    )
    without_returns = per_cycle_returns(
        best_without["actions"], confirm_labels, confirm_payouts_call, payout_put_rates=confirm_payouts_put
    )
    boot_vs_abstain = paired_day_block_bootstrap(
        confirm_days, champ_returns, [0.0] * len(confirm_labels), replicas=bootstrap_replicas, seed=seed
    )
    boot_vs_without = paired_day_block_bootstrap(
        confirm_days, champ_returns, without_returns, replicas=bootstrap_replicas, seed=seed
    )
    x_confirm = x_all[split.confirm_idx]
    artifacts_info = {}
    for key, cand, sub_dir, ver in (
        ("champion", champion, "artifact", artifact_ver),
        ("baseline", best_without, "artifact_baseline", f"{experiment_id}-baseline"),
        ("with_laya", best_with, "artifact_with_laya", f"{experiment_id}-with-laya"),
    ):
        dig, ok = save_and_verify_artifact(
            output_dir / sub_dir,
            cand,
            all_cols=all_cols,
            x_confirm=x_confirm,
            manifest_raw=manifest_raw,
            artifact_ver=ver,
            min_support=min_support,
            split=split,
        )
        artifacts_info[key] = {"digest": dig, "parity_ok": ok}
    parity_ok = all(info["parity_ok"] for info in artifacts_info.values())
    negative_result = boot_vs_abstain.ci_low <= 0.0 or champion["evaluation"].return_per_cycle <= 0.0
    notes = (
        f"Campeao={champion['name']} | parity_ok={parity_ok} | "
        f"resultado={'NEGATIVO/NAO_PROMOVER' if negative_result else 'POSITIVO'} | "
        f"diff_vs_sem_laya={boot_vs_without.mean_diff:+.6f} "
        f"[{boot_vs_without.ci_low:+.6f}, {boot_vs_without.ci_high:+.6f}]"
    )
    all_evals = [
        *baseline_evals,
        *(c["evaluation"] for c in (*candidates_without, *candidates_with)),
        *ablation_evals,
        *gate_evals,
    ]
    report_json, report_md = write_experiment_report(
        output_dir, experiment_id, all_evals, bootstrap_vs_abstain=boot_vs_abstain, notes=notes
    )
    details_path = output_dir / f"{experiment_id}_details.json"
    details_payload = build_pipeline_details_payload(
        champion=champion,
        artifacts_info=artifacts_info,
        parity_ok=parity_ok,
        bundle=bundle,
        manifest_raw=manifest_raw,
        negative_result=negative_result,
        boot_vs_abstain=boot_vs_abstain,
        boot_vs_without=boot_vs_without,
        candidates=[*candidates_without, *candidates_with],
    )
    details_path.write_text(json.dumps(details_payload, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "experiment_id": experiment_id,
        "champion": champion["name"],
        "artifact_digest": artifacts_info["champion"]["digest"],
        "parity_ok": parity_ok,
        "negative_result": negative_result,
        "report_json": str(report_json),
        "report_md": str(report_md),
        "details_json": str(details_path),
    }
