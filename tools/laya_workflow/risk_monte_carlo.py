"""Simulacao Monte Carlo de risco de ruina e drawdown para kelly_recovery."""

from __future__ import annotations

import numpy as np

from src.domain.risk.kelly_recovery import size_kelly_recovery


def simulate_risk_strategies(
    win_probs: tuple[float, ...] = (0.50, 0.54, 0.58, 0.62),
    *,
    payout_rate: float = 0.783,
    n_paths: int = 2000,
    n_trades: int = 200,
    initial_balance: float = 10000.0,
    seed: int = 17,
) -> dict:
    """Compara floor+recovery 5%, kelly seletivo puro e recovery com teto de divida."""
    rng = np.random.default_rng(seed)
    strategies = ("floor_recovery_5pct", "kelly_selective", "recovery_capped_debt")
    results: dict[str, dict] = {}
    for p_win in win_probs:
        key = f"p={p_win:.2f}"
        results[key] = {}
        outcomes = rng.random((n_paths, n_trades)) < p_win
        for strat in strategies:
            finals = np.empty(n_paths, dtype=np.float64)
            max_dds = np.empty(n_paths, dtype=np.float64)
            for path_idx in range(n_paths):
                bal = initial_balance
                hwm = bal
                pending = 0.0
                max_dd = 0.0
                for t in range(n_trades):
                    if bal < 10.0:
                        break
                    if strat == "kelly_selective":
                        sized = size_kelly_recovery(
                            bal,
                            p_win,
                            payout_rate,
                            0.0,
                            fraction=0.05,
                            max_base_pct=0.0125,
                            recovery_enabled=False,
                        )
                        if sized.edge <= 0.0:
                            continue
                        stake = sized.stake
                    else:
                        eff_pending = min(pending, bal * 0.15) if strat == "recovery_capped_debt" else pending
                        stake = size_kelly_recovery(
                            bal, p_win, payout_rate, eff_pending, fraction=0.05, max_base_pct=0.0125
                        ).stake
                    if outcomes[path_idx, t]:
                        pnl = stake * payout_rate
                        pending = max(0.0, pending - pnl)
                    else:
                        pnl = -stake
                        pending += stake
                    bal += pnl
                    hwm = max(hwm, bal)
                    max_dd = max(max_dd, (hwm - bal) / hwm * 100.0)
                finals[path_idx] = bal
                max_dds[path_idx] = max_dd
            results[key][strat] = {
                "prob_dd_20pct": float(np.mean(max_dds >= 20.0)),
                "mean_max_dd_pct": float(np.mean(max_dds)),
                "median_final_balance": float(np.median(finals)),
                "p05_final_balance": float(np.percentile(finals, 5)),
            }
    return {"payout_rate": payout_rate, "n_paths": n_paths, "n_trades": n_trades, "scenarios": results}
