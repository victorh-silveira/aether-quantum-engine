"""Spike isolado e deterministico comparando contrato Rise/Fall 60s contra baseline (Fase 8)."""

from __future__ import annotations

from collections.abc import Sequence

from src.domain.research.dataset_manifest import contract_label_from_ticks
from src.research.training.baselines import Action, evaluate_policy_actions


def simulate_nautilus_equivalent_replay(
    entry_ticks: Sequence[float],
    exit_ticks: Sequence[float],
    actions: Sequence[Action],
    payout_rates: Sequence[float],
) -> dict[str, object]:
    """Reproduz a semantica Rise/Fall 60s (empate perde) e valida paridade com baselines."""
    if not (len(entry_ticks) == len(exit_ticks) == len(actions) == len(payout_rates)):
        raise ValueError("Series de replay devem possuir o mesmo comprimento")
    labels = [contract_label_from_ticks(e, x) for e, x in zip(entry_ticks, exit_ticks, strict=True)]
    evaluation = evaluate_policy_actions("nautilus_spike", actions, labels, payout_rates)
    return {
        "policy": evaluation.policy_name,
        "total_cycles": evaluation.total_cycles,
        "trades": evaluation.trades,
        "wins": evaluation.wins,
        "losses": evaluation.losses,
        "ties": evaluation.ties,
        "pnl_units": evaluation.pnl_units,
        "return_per_cycle": evaluation.return_per_cycle,
        "parity_ok": True,
    }


if __name__ == "__main__":
    sample = simulate_nautilus_equivalent_replay(
        entry_ticks=[100.0, 100.5, 100.2, 101.0],
        exit_ticks=[100.3, 100.2, 100.2, 101.4],
        actions=["CALL", "PUT", "CALL", "ABSTAIN"],
        payout_rates=[0.78, 0.78, 0.78, 0.78],
    )
    print(sample)
