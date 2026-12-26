"""Testes unitarios do motor unificado de sombra e gates virtuais."""

from src.application.services.orchestrator.unified_shadow_engine import (
    ShadowBoundaryEvent,
    UnifiedShadowEngine,
    VirtualGateBook,
)
from src.domain.decision.ev_policy import CalibratedProbabilities


def test_virtual_gate_book():
    """Valida abertura e reset do contador de perdas virtuais consecutivas."""
    always = VirtualGateBook(threshold=0)
    assert always.allows() is True

    gate = VirtualGateBook(threshold=2)
    assert gate.allows() is False
    gate.record_outcome(won=False)
    assert gate.allows() is False
    gate.record_outcome(won=False)
    assert gate.allows() is True
    gate.record_outcome(won=True)
    assert gate.allows() is False


def test_unified_shadow_engine_evaluates_and_summarizes():
    """Executa politicas em paralelo sobre a mesma fronteira e resume decisoes."""
    engine = UnifiedShadowEngine(min_ev_margin=0.0, virtual_gate_thresholds=(0, 1))
    strong_call = CalibratedProbabilities(
        p_call=0.65,
        p_put=0.30,
        p_tie=0.05,
        p_call_lower=0.60,
        p_put_lower=0.25,
        artifact_version="m1-v1",
    )
    weak = CalibratedProbabilities(
        p_call=0.50,
        p_put=0.45,
        p_tie=0.05,
        p_call_lower=0.45,
        p_put_lower=0.40,
        artifact_version="m1-v1",
    )
    event = ShadowBoundaryEvent(
        boundary_epoch=1700000000,
        symbol="R_10",
        payout_net_call=0.78,
        payout_net_put=0.78,
        probabilities_by_policy={"strong": strong_call, "weak": weak},
    )
    results = engine.evaluate_boundary(event)
    assert len(results) == 4
    by_key = {(policy, thr): dec.action for policy, thr, dec in results}
    assert by_key[("strong", 0)] == "CALL"
    assert by_key[("strong", 1)] == "ABSTAIN"
    assert by_key[("weak", 0)] == "ABSTAIN"

    engine.settle_virtual("strong", won=False)
    results_after = engine.evaluate_boundary(event)
    by_key_after = {(policy, thr): dec.action for policy, thr, dec in results_after}
    assert by_key_after[("strong", 1)] == "CALL"

    summary = engine.summary_counts()
    assert summary["strong"]["CALL"] == 3
    assert summary["strong"]["ABSTAIN"] == 1
    assert summary["weak"]["ABSTAIN"] == 4
