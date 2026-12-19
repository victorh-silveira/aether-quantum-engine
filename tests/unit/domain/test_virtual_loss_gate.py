"""Testes unitarios para a maquina de estado de Loss Virtual."""

from src.domain.models.trade import TradeDirection
from src.domain.services.virtual_loss_gate import (
    VirtualLossState,
    VirtualPendingDecision,
    settle_virtual_decision,
    should_trade_demo,
)


def test_virtual_loss_consecutive_and_tie_is_loss():
    """Empate conta como LOSS e WIN zera contador no modo consecutive."""
    s0 = VirtualLossState(losses=0, pending=VirtualPendingDecision(300, TradeDirection.CALL, 100.0))
    s_same_bar, outcome_none = settle_virtual_decision(s0, 300, 101.0)
    assert s_same_bar is s0 and outcome_none is None

    s1, out1 = settle_virtual_decision(s0, 600, 100.0, mode="consecutive")
    assert out1 == "LOSS" and s1.losses == 1 and s1.pending is None

    s1_put = VirtualLossState(losses=1, pending=VirtualPendingDecision(600, TradeDirection.PUT, 100.0))
    s2, out2 = settle_virtual_decision(s1_put, 900, 101.0, mode="consecutive")
    assert out2 == "LOSS" and s2.losses == 2

    s2_win = VirtualLossState(losses=2, pending=VirtualPendingDecision(900, TradeDirection.PUT, 100.0))
    s3, out3 = settle_virtual_decision(s2_win, 1200, 99.5, mode="consecutive")
    assert out3 == "WIN" and s3.losses == 0


def test_virtual_loss_accumulated_keeps_losses_on_win():
    """No modo accumulated, WIN nao zera perdas acumuladas."""
    s = VirtualLossState(losses=3, pending=VirtualPendingDecision(300, TradeDirection.CALL, 100.0))
    s_next, out = settle_virtual_decision(s, 600, 101.0, mode="accumulated")
    assert out == "WIN" and s_next.losses == 3


def test_virtual_loss_m1_discards_gap_and_preserves_period():
    """Uma vela posterior ao alvo M1 não gera resultado fictício."""
    pending = VirtualPendingDecision(600, TradeDirection.CALL, 100.0)
    state = VirtualLossState(losses=1, pending=pending, period_seconds=60)
    assert VirtualLossState.from_dict(state.to_dict()) == state
    assert settle_virtual_decision(state, 660, 99.0, granularity=60) == (
        VirtualLossState(losses=2, period_seconds=60),
        "LOSS",
    )
    assert settle_virtual_decision(state, 720, 99.0, granularity=60) == (VirtualLossState(period_seconds=60), "GAP")


def test_virtual_loss_serialization_and_threshold():
    """Serializacao roundtrip e fallback defensivo funcionam sem falhas."""
    state = VirtualLossState(losses=2, pending=VirtualPendingDecision(600, TradeDirection.CALL, 4950.25))
    restored = VirtualLossState.from_dict(state.to_dict())
    assert restored == state
    assert VirtualLossState.from_dict(None) == VirtualLossState()
    assert VirtualLossState.from_dict({"losses": "bad", "pending": {"direction": "INVALID"}}) == VirtualLossState()
    assert VirtualPendingDecision.from_dict(None) is None
    assert VirtualPendingDecision.from_dict({"direction": "CALL", "epoch": "bad"}) is None
    assert should_trade_demo(3, 4) is False
    assert should_trade_demo(4, 4) is True
    assert should_trade_demo(0, 0) is True
