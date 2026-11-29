"""Benchmark tabular Purged Walk-Forward (Kill-Switch Go/No-Go) no R_10 M5."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.market_data import Candle
from tools.laya_workflow.evaluation import _compute_ece, _select_tau


_FEATURE_NAMES = (
    "ema_spread_atr",
    "ema20_slope",
    "ema50_slope",
    "rsi_7",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "macd_hist_delta",
    "stoch_k",
    "stoch_d",
    "cci_14",
    "cmo_14",
    "williams_r_14",
    "roc_14",
    "adx_14",
    "di_diff_14",
    "adx_20",
    "di_diff_20",
    "atr_ratio",
    "bollinger_pct_b",
    "bollinger_width",
    "keltner_pct_b",
    "hurst_14",
    "body_atr",
    "upper_wick_atr",
    "lower_wick_atr",
    "candle_dir",
    "streak",
    "session_zscore",
)


def load_tabular_features(directory: Path, *, period: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Extrai matriz causal de indicadores e rotulo binario M5 sem vazamento futuro."""
    df = pl.read_parquet(directory / "candles.parquet").sort("epoch")
    candles = [
        Candle(
            str(r.get("symbol", "R_10")),
            float(r["open"]),
            float(r["high"]),
            float(r["low"]),
            float(r["close"]),
            datetime.fromtimestamp(int(r["epoch"]), tz=UTC),
            int(r["epoch"]),
        )
        for r in df.to_dicts()
    ]
    features: list[list[float]] = []
    targets: list[int] = []
    for idx in range(119, len(candles) - 1):
        curr, nxt = candles[idx], candles[idx + 1]
        if nxt.epoch - curr.epoch != period or nxt.close == curr.close:
            continue
        snap = compute_indicators(candles[idx - 119 : idx + 1]).to_dict()
        features.append([float(snap[name]) for name in _FEATURE_NAMES])
        targets.append(1 if nxt.close > curr.close else 0)
    return np.asarray(features, dtype=np.float64), np.asarray(targets, dtype=np.int64)


def _score_probs(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    tau: float,
    payout_rate: float = 0.75,
) -> dict:
    """Computa metricas probabilisticas e EV liquido para um vetor OOF."""
    preds = (probs >= 0.5).astype(np.int64)
    confs = np.maximum(probs, 1.0 - probs)
    hits = (preds == y_true).astype(np.int64)
    clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    log_loss = float(-np.mean(y_true * np.log(clipped) + (1 - y_true) * np.log(1.0 - clipped)))
    brier = float(np.mean((probs - y_true) ** 2))
    mask = confs >= tau
    sel_n = int(np.sum(mask))
    sel_hits = int(np.sum(hits[mask])) if sel_n else 0
    sel_acc = (sel_hits / sel_n) if sel_n else 0.0
    breakeven = 1.0 / (1.0 + payout_rate)
    p_val = float(binomtest(sel_hits, sel_n, p=breakeven, alternative="greater").pvalue) if sel_n else 1.0
    call_mask = y_true == 1
    put_mask = y_true == 0
    rec_call = float(np.mean(preds[call_mask] == 1)) if np.any(call_mask) else 0.0
    rec_put = float(np.mean(preds[put_mask] == 0)) if np.any(put_mask) else 0.0
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(hits)),
        "balanced_accuracy": 0.5 * (rec_call + rec_put),
        "brier": brier,
        "log_loss": log_loss,
        "ece": float(_compute_ece(confs.tolist(), hits.tolist())),
        "predicted_call_fraction": float(np.mean(preds == 1)),
        "tau": float(tau),
        "selective_n": sel_n,
        "selective_coverage": sel_n / len(y_true),
        "selective_accuracy": sel_acc,
        "selective_ev_75": (sel_acc * 0.75 - (1.0 - sel_acc)) if sel_n else -1.0,
        "selective_ev_783": (sel_acc * 0.783 - (1.0 - sel_acc)) if sel_n else -1.0,
        "binomial_p_value_75": p_val,
    }


def _fit_predict_fold(
    model_name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    x_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Treina modelo tabular no fold sem vazamento e prediz validacao e teste OOF."""
    if model_name == "logreg_l2":
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)
        clf = LogisticRegression(C=0.1, max_iter=500, random_state=17)
        clf.fit(x_tr_s, y_tr)
        return clf.predict_proba(scaler.transform(x_val))[:, 1], clf.predict_proba(scaler.transform(x_te))[:, 1]
    clf = HistGradientBoostingClassifier(
        max_depth=3,
        min_samples_leaf=200,
        learning_rate=0.05,
        max_iter=150,
        l2_regularization=1.0,
        random_state=17,
    )
    clf.fit(x_tr, y_tr)
    return clf.predict_proba(x_val)[:, 1], clf.predict_proba(x_te)[:, 1]


def run_walk_forward_benchmark(
    directory: Path,
    *,
    n_folds: int = 5,
    embargo: int = 12,
    payout_rate: float = 0.75,
    period: int = 300,
) -> dict:
    """Executa Purged Walk-Forward (5 folds, embargo=12) e decide GO / NO-GO."""
    x, y = load_tabular_features(directory, period=period)
    total = len(y)
    if total < 500:
        raise ValueError("Amostras insuficientes para benchmark Walk-Forward")
    fold_size = total // (n_folds + 2)
    models = ("logreg_l2", "hist_gbdt")
    summary: dict[str, dict] = {}
    breakeven = 1.0 / (1.0 + payout_rate)
    go_signal = False
    for name in models:
        oof_probs: list[np.ndarray] = []
        oof_targets: list[np.ndarray] = []
        fold_reports: list[dict] = []
        taus: list[float] = []
        for fold in range(n_folds):
            train_end = fold_size * (fold + 2)
            test_start = train_end + embargo
            test_end = min(total, test_start + fold_size)
            if test_end - test_start < 50:
                continue
            val_cut = max(100, int(train_end * 0.85))
            fit_end = max(50, val_cut - embargo)
            p_val, p_te = _fit_predict_fold(
                name, x[:fit_end], y[:fit_end], x[val_cut:train_end], x[test_start:test_end]
            )
            val_confs = np.maximum(p_val, 1.0 - p_val).tolist()
            val_hits = ((p_val >= 0.5).astype(np.int64) == y[val_cut:train_end]).astype(np.int64).tolist()
            tau = _select_tau(val_confs, val_hits, payout_rate)
            taus.append(tau)
            fold_m = _score_probs(p_te, y[test_start:test_end], tau=tau, payout_rate=payout_rate)
            fold_m["fold"] = fold + 1
            fold_reports.append(fold_m)
            oof_probs.append(p_te)
            oof_targets.append(y[test_start:test_end])
        all_p = np.concatenate(oof_probs)
        all_y = np.concatenate(oof_targets)
        mean_tau = float(sum(taus) / len(taus)) if taus else 0.50
        agg = _score_probs(all_p, all_y, tau=mean_tau, payout_rate=payout_rate)
        passed = (
            agg["selective_coverage"] >= 0.10
            and agg["selective_accuracy"] > breakeven
            and agg["binomial_p_value_75"] < 0.05
        )
        go_signal = go_signal or passed
        summary[name] = {"oof": agg, "folds": fold_reports, "passed_kill_switch": bool(passed)}
    return {
        "samples": int(total),
        "n_folds": n_folds,
        "embargo_bars": embargo,
        "breakeven_75": breakeven,
        "kill_switch": "GO" if go_signal else "NO-GO",
        "models": summary,
    }
