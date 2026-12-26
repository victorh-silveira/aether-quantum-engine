"""Politicas baseline e avaliacao economica para contratos Rise/Fall M1."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np


ContractLabel = Literal["CALL", "PUT", "EMPATE"]
Action = Literal["CALL", "PUT", "ABSTAIN"]


@dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    """Metricas economicas padronizadas por ciclo (incluindo abstencao e lacunas)."""

    policy_name: str
    total_cycles: int
    trades: int
    wins: int
    losses: int
    ties: int
    pnl_units: float
    return_per_cycle: float
    return_per_stake: float
    max_drawdown_units: float
    coverage: float


def evaluate_policy_actions(
    policy_name: str,
    actions: Sequence[Action],
    labels: Sequence[ContractLabel],
    payout_rates: Sequence[float],
) -> PolicyEvaluation:
    """Calcula retorno por ciclo, por stake, cobertura e drawdown (empate perde)."""
    n = len(labels)
    if len(actions) != n or len(payout_rates) != n:
        raise ValueError("actions, labels e payout_rates devem ter o mesmo tamanho")
    if n == 0:
        return PolicyEvaluation(policy_name, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    pnl = 0.0
    peak = 0.0
    max_dd = 0.0
    trades = 0
    wins = 0
    losses = 0
    ties = 0
    for action, label, payout_rate in zip(actions, labels, payout_rates, strict=True):
        if action == "ABSTAIN":
            continue
        trades += 1
        if label == "EMPATE":
            ties += 1
            losses += 1
            pnl -= 1.0
        elif action == label:
            wins += 1
            pnl += float(payout_rate)
        else:
            losses += 1
            pnl -= 1.0
        peak = max(peak, pnl)
        max_dd = max(max_dd, peak - pnl)
    return PolicyEvaluation(
        policy_name=policy_name,
        total_cycles=n,
        trades=trades,
        wins=wins,
        losses=losses,
        ties=ties,
        pnl_units=pnl,
        return_per_cycle=pnl / n,
        return_per_stake=(pnl / trades) if trades > 0 else 0.0,
        max_drawdown_units=max_dd,
        coverage=trades / n,
    )


def baseline_actions(kind: Literal["abstain", "always_call", "always_put"], n: int) -> list[Action]:
    """Gera acoes de referencia obrigatorias (abstencao, sempre CALL ou sempre PUT)."""
    if n < 0:
        raise ValueError("n nao pode ser negativo")
    mapping: dict[str, Action] = {
        "abstain": "ABSTAIN",
        "always_call": "CALL",
        "always_put": "PUT",
    }
    return [mapping[kind]] * n


def momentum_actions(prev_returns: Sequence[float]) -> list[Action]:
    """Baseline simples de continuacao baseado no sinal do retorno anterior."""
    out: list[Action] = []
    for ret in prev_returns:
        if ret > 0.0:
            out.append("CALL")
        elif ret < 0.0:
            out.append("PUT")
        else:
            out.append("ABSTAIN")
    return out


def mean_reversion_actions(prev_returns: Sequence[float]) -> list[Action]:
    """Baseline simples de reversao baseado no sinal oposto ao retorno anterior."""
    out: list[Action] = []
    for ret in prev_returns:
        if ret > 0.0:
            out.append("PUT")
        elif ret < 0.0:
            out.append("CALL")
        else:
            out.append("ABSTAIN")
    return out


def temporal_purge_split(
    epochs: Sequence[int],
    *,
    train_end_epoch: int,
    purge_seconds: int = 60,
    confirm_start_epoch: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Retorna indices de treino e confirmacao separados por purga temporal estrita."""
    arr = np.asarray(epochs, dtype=np.int64)
    train_idx = np.nonzero(arr <= (train_end_epoch - purge_seconds))[0]
    confirm_idx = np.nonzero(arr >= confirm_start_epoch)[0]
    return train_idx, confirm_idx
