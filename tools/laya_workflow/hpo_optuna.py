"""Otimizacao bayesiana (Optuna TPE) de skip_policy exclusivamente em selection.jsonl."""

from __future__ import annotations

import math

import optuna

from src.domain.indicators.technical_indicators import IndicatorSnapshot
from src.domain.models.laya_decision import LayaDecision
from src.domain.services.laya_skip_policy import evaluate_laya_skip


def _eval_slice(
    snapshots: list[IndicatorSnapshot],
    decisions: list[LayaDecision],
    y_true: list[int],
    policy: dict,
    payout_rate: float,
) -> tuple[float, int]:
    cfg = {"laya": {"skip_policy": {"enabled": True, **policy}}}
    hits = total = 0
    for snap, dec, y in zip(snapshots, decisions, y_true, strict=True):
        if evaluate_laya_skip(dec, snap, cfg).should_skip:
            continue
        total += 1
        pred = 1 if dec.direction.name == "CALL" else 0
        hits += int(pred == y)
    if total < max(20, int(0.10 * len(y_true))):
        return -1.0, total
    acc = hits / total
    ev = acc * payout_rate - (1.0 - acc)
    return ev * math.sqrt(total), total


def optimize_skip_policy(
    snapshots: list[IndicatorSnapshot],
    decisions: list[LayaDecision],
    y_true: list[int],
    *,
    payout_rate: float = 0.75,
    n_trials: int = 40,
) -> dict:
    """Otimiza thresholds de laya.skip_policy com split interno 70/30 sem tocar test.jsonl."""
    if len(y_true) < 60:
        raise ValueError("Amostras insuficientes em selection para HPO")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cut = int(len(y_true) * 0.70)

    def objective(trial: optuna.Trial) -> float:
        policy = {
            "min_probability": trial.suggest_float("min_probability", 0.50, 0.64, step=0.01),
            "min_body_atr": trial.suggest_float("min_body_atr", 0.05, 0.30, step=0.05),
            "bb_extreme_margin": trial.suggest_float("bb_extreme_margin", 0.0, 0.10, step=0.05),
            "max_counter_wick_atr": trial.suggest_float("max_counter_wick_atr", 0.50, 1.25, step=0.25),
            "block_counter_momentum": trial.suggest_categorical("block_counter_momentum", [True, False]),
        }
        score_tr, _ = _eval_slice(snapshots[:cut], decisions[:cut], y_true[:cut], policy, payout_rate)
        score_va, _ = _eval_slice(snapshots[cut:], decisions[cut:], y_true[cut:], policy, payout_rate)
        return min(score_tr, score_va)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=17))
    study.optimize(objective, n_trials=int(n_trials))
    return {"best_params": dict(study.best_params), "best_value": float(study.best_value), "n_trials": int(n_trials)}
