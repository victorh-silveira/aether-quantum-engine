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
    max_loss_streak: int = 0
    abstentions: int = 0


def evaluate_policy_actions(
    policy_name: str,
    actions: Sequence[Action],
    labels: Sequence[ContractLabel],
    payout_rates: Sequence[float],
    *,
    payout_put_rates: Sequence[float] | None = None,
) -> PolicyEvaluation:
    """Calcula retorno por ciclo, por stake, cobertura, sequencia de perdas e drawdown."""
    n = len(labels)
    if len(actions) != n or len(payout_rates) != n:
        raise ValueError("actions, labels e payout_rates devem ter o mesmo tamanho")
    if payout_put_rates is not None and len(payout_put_rates) != n:
        raise ValueError("payout_put_rates deve ter o mesmo tamanho de labels")
    if n == 0:
        return PolicyEvaluation(policy_name, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    pnl = 0.0
    peak = 0.0
    max_dd = 0.0
    trades = 0
    wins = 0
    losses = 0
    ties = 0
    abstentions = 0
    cur_loss_streak = 0
    max_loss_streak = 0
    put_rates = payout_rates if payout_put_rates is None else payout_put_rates
    for action, label, call_rate, put_rate in zip(actions, labels, payout_rates, put_rates, strict=True):
        if action == "ABSTAIN":
            abstentions += 1
            continue
        trades += 1
        eff_rate = put_rate if action == "PUT" else call_rate
        if label == "EMPATE":
            ties += 1
            losses += 1
            pnl -= 1.0
            cur_loss_streak += 1
            max_loss_streak = max(max_loss_streak, cur_loss_streak)
        elif action == label:
            wins += 1
            pnl += float(eff_rate)
            cur_loss_streak = 0
        else:
            losses += 1
            pnl -= 1.0
            cur_loss_streak += 1
            max_loss_streak = max(max_loss_streak, cur_loss_streak)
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
        max_loss_streak=max_loss_streak,
        abstentions=abstentions,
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


def raw_laya_actions(
    score_calls: Sequence[float],
    score_puts: Sequence[float],
    *,
    min_prob: float = 0.5,
) -> list[Action]:
    """Baseline de referencia do Laya bruto sem calibracao nem modelo tabular."""
    if len(score_calls) != len(score_puts):
        raise ValueError("score_calls e score_puts devem ter o mesmo tamanho")
    out: list[Action] = []
    for p_call, p_put in zip(score_calls, score_puts, strict=True):
        if p_call >= p_put and p_call > min_prob:
            out.append("CALL")
        elif p_put > p_call and p_put > min_prob:
            out.append("PUT")
        else:
            out.append("ABSTAIN")
    return out


def per_cycle_returns(
    actions: Sequence[Action],
    labels: Sequence[ContractLabel],
    payout_rates: Sequence[float],
    *,
    payout_put_rates: Sequence[float] | None = None,
) -> list[float]:
    """Calcula retorno unitario por ciclo para bootstrap pareado em blocos diarios."""
    if len(actions) != len(labels) or len(actions) != len(payout_rates):
        raise ValueError("actions, labels e payout_rates devem ter o mesmo tamanho")
    if payout_put_rates is not None and len(payout_put_rates) != len(labels):
        raise ValueError("payout_put_rates deve ter o mesmo tamanho de labels")
    put_rates = payout_rates if payout_put_rates is None else payout_put_rates
    out: list[float] = []
    for action, label, call_rate, put_rate in zip(actions, labels, payout_rates, put_rates, strict=True):
        if action == "ABSTAIN":
            out.append(0.0)
        elif action == label:
            out.append(float(put_rate if action == "PUT" else call_rate))
        else:
            out.append(-1.0)
    return out


def apply_virtual_gate_actions(
    actions: Sequence[Action],
    labels: Sequence[ContractLabel],
    *,
    threshold: int,
) -> list[Action]:
    """Aplica gate de perdas virtuais consecutivas (0, 1, 2 ou 3) sobre uma politica."""
    if len(actions) != len(labels):
        raise ValueError("actions e labels devem ter o mesmo tamanho")
    if threshold < 0:
        raise ValueError("threshold nao pode ser negativo")
    if threshold == 0:
        return list(actions)
    out: list[Action] = []
    virtual_losses = 0
    for action, label in zip(actions, labels, strict=True):
        if action == "ABSTAIN":
            out.append("ABSTAIN")
            continue
        won = action == label
        if virtual_losses < threshold:
            out.append("ABSTAIN")
            virtual_losses = 0 if won else virtual_losses + 1
        else:
            out.append(action)
            if won:
                virtual_losses = 0
    return out
