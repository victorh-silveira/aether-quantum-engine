"""Testes unitarios da ponte tipada entre observacao de sombra e motor EV."""

from src.application.services.orchestrator.shadow_decision_bridge import evaluate_shadow_observation
from src.application.services.orchestrator.unified_shadow_engine import UnifiedShadowEngine
from src.domain.decision.ev_policy import CalibratedProbabilities


def test_evaluate_shadow_observation_forwards_to_engine():
    """Encaminha fronteira tipada e retorna decisoes para cada politica e gate."""
    engine = UnifiedShadowEngine(min_ev_margin=0.0, virtual_gate_thresholds=(0,))
    probs = CalibratedProbabilities(
        p_call=0.65,
        p_put=0.30,
        p_tie=0.05,
        p_call_lower=0.60,
        p_put_lower=0.25,
        artifact_version="m1-v1",
    )
    results = evaluate_shadow_observation(
        engine,
        boundary_epoch=1700000000,
        symbol="R_10",
        payout_net_call=0.78,
        payout_net_put=0.78,
        probabilities_by_policy={"calibrated": probs},
    )
    assert len(results) == 1
    assert results[0][0] == "calibrated"
    assert results[0][1] == 0
    assert results[0][2].action == "CALL"
