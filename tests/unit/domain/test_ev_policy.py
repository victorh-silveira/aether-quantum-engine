"""Testes unitarios da politica de decisao por EV conservador e abstencao."""

from __future__ import annotations

import pytest

from src.domain.decision.ev_policy import (
    CalibratedProbabilities,
    breakeven_probability,
    conservative_ev,
    decide_by_conservative_ev,
    wilson_lower_bound,
)


def test_wilson_breakeven_e_ev_conservador() -> None:
    """Valida limites matematicos basicos para payout de 78%."""
    assert wilson_lower_bound(0, 0) == 0.0
    assert 0.50 < wilson_lower_bound(60, 100) < 0.60
    assert breakeven_probability(0.78) == pytest.approx(1.0 / 1.78)
    assert conservative_ev(0.60, 0.78) > 0.0
    assert conservative_ev(0.50, 0.78) < 0.0
    with pytest.raises(ValueError, match="net_payout_rate"):
        breakeven_probability(0.0)
    with pytest.raises(ValueError, match="prob_lower"):
        conservative_ev(1.2, 0.78)
    with pytest.raises(ValueError, match="net_payout_rate"):
        conservative_ev(0.5, -0.1)


def test_calibrated_probabilities_valida_invariantes() -> None:
    """Garante soma unitaria, limites inferiores validos e versao preenchida."""
    with pytest.raises(ValueError, match="intervalo|estar em"):
        CalibratedProbabilities(1.2, 0.0, 0.0, 0.0, 0.0, "v1")
    with pytest.raises(ValueError, match="somar 1.0"):
        CalibratedProbabilities(0.5, 0.4, 0.0, 0.4, 0.3, "v1")
    with pytest.raises(ValueError, match="Limite inferior"):
        CalibratedProbabilities(0.5, 0.4, 0.1, 0.6, 0.3, "v1")
    with pytest.raises(ValueError, match="artifact_version"):
        CalibratedProbabilities(0.5, 0.4, 0.1, 0.4, 0.3, "  ")


def test_decide_by_conservative_ev_escolhe_melhor_lado_ou_abstem() -> None:
    """Seleciona CALL, PUT ou ABSTAIN exclusivamente pelo maior EV conservador."""
    call_probs = CalibratedProbabilities(0.65, 0.34, 0.01, 0.60, 0.30, "m-v1")
    assert decide_by_conservative_ev(call_probs, payout_call=0.78, payout_put=0.78).action == "CALL"

    put_probs = CalibratedProbabilities(0.30, 0.68, 0.02, 0.25, 0.62, "m-v1")
    assert decide_by_conservative_ev(put_probs, payout_call=0.78, payout_put=0.78).action == "PUT"

    flat_probs = CalibratedProbabilities(0.52, 0.47, 0.01, 0.48, 0.43, "m-v1")
    abstain = decide_by_conservative_ev(flat_probs, payout_call=0.78, payout_put=0.78)
    assert abstain.action == "ABSTAIN" and abstain.reason == "ev_insuficiente"

    with pytest.raises(ValueError, match="min_ev_margin"):
        decide_by_conservative_ev(call_probs, payout_call=0.78, payout_put=0.78, min_ev_margin=-0.01)
