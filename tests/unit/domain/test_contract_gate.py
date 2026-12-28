"""Valida seleção, restauração e liquidação por ticks sem rota de compra."""

import json

import pytest

from src.domain.services.contract_gate import ContractBook
from src.shared.paths import repo_path


CONFIG = json.loads(repo_path("config", "settings.json").read_text())
CONFIG["risk_management"]["sizing"] = {"mode": "kelly_selective"}
CONFIG["laya"]["virtual_loss"]["threshold"] = 2


def book(*, candidate=True, fixed=False):
    return ContractBook(CONFIG, 1000.0, candidate=candidate, fixed=fixed)


def step(b, t, *, p=(0.25, 0.75), score=(0.7, 0.3), side="CALL", delay=2, close=100, spot=100, **kwargs):
    now = t + delay
    quote = {"spot": spot, "spot_time": now, "start": now, "expiry": now + 60, "ask": 1, "payout": 1.8}
    params = {"quotes": {"call": quote, "put": quote.copy()}, "atr": 1, "start": now}
    params.update(kwargs)
    return b.step(t, close, original=side, scores=score, probabilities=p, **params)


def ticks(t, end=101):
    return [(t + 2, 1), (t + 4, 100), (t + 62, end)]


@pytest.mark.parametrize("fixed", [True, False])
def test_duas_perdas_com_veto_e_retomada(fixed):
    b = book(fixed=fixed)
    assert step(b, 60) == "VIRTUAL"
    assert b.direction == "PUT"
    assert b.settle(ticks(60, 100)) == 0
    assert b.losses == 1
    assert step(b, 120, p=(0.5, 0.5)) == "SKIP"
    assert step(b, 180) == "VIRTUAL"
    state = json.loads(json.dumps(b.to_dict()))
    assert step(b, 240) == "SKIP"
    b = book(fixed=fixed)
    b.restore(state)
    assert b.settle(ticks(180)) == 0
    assert b.losses == 2
    assert step(b, 240, delay=15) == "SKIP"
    assert step(b, 240) == "SKIP"
    assert step(b, 300, delay=13) == "TRADE"
    assert b.settle([(314, 100), (372, 101)]) == (-1 if fixed else -5)
    assert b.losses == 0
    assert b.settle(None) is None
    assert step(b, 360) == "VIRTUAL"
    assert b.settle(ticks(360, 99)) == 0
    assert b.losses == 0


def test_lacuna():
    b = book()
    assert step(b, 60) == "VIRTUAL"
    assert b.settle(ticks(60)) == 0
    assert step(b, 120) == "VIRTUAL"
    for prices in ([], [(124, 101)], [(130, 101), (182, 102)], [(124, 100), (182, float("nan"))]):
        assert b.settle(prices) is None
        assert b.pending is not None
    assert b.settle(None) is None
    assert b.pending is None and b.losses == 0


def test_referencia():
    b = book(candidate=False)
    assert step(b, 60) == "VIRTUAL" and b.pending is None
    assert step(b, 120) == "VIRTUAL"
    assert step(b, 240) == "VIRTUAL" and b.losses == 0
    assert step(b, 300, close=101) == "VIRTUAL" and b.losses == 0
    assert step(b, 360) == "VIRTUAL" and b.losses == 1
    assert step(b, 420, score=(0.50, 0.50)) == "SKIP"
    assert step(b, 480) == "TRADE" and b.direction == "CALL"
    assert b.settle(ticks(480)) == 4


def test_revalidacao():
    b = book()
    b.restore(b.to_dict())
    assert step(b, 60, quotes={}) == "SKIP"
    assert step(b, 120, atr=0) == "SKIP"
    assert step(b, 180, spot=101) == "SKIP"
    assert step(b, 240, lower=(0.2, 0.50)) == "SKIP"
    assert step(b, 300, start=315) == "SKIP"
    assert step(b, 360, start=369) == "SKIP"
    assert step(b, 420, p=(0.65, 0.35), lower=(0.6, 0.25)) == "VIRTUAL"
    assert b.direction == "CALL"


def test_rejeita_par_e_estado_incompativeis():
    b = book()
    with pytest.raises(ValueError):
        b.restore(book(fixed=True).to_dict())
    quote = {"spot": 100, "spot_time": 62, "start": 62, "expiry": 122, "ask": 1, "payout": 1.8}
    assert step(b, 60, quotes={"call": quote, "put": {**quote, "spot": 101}}) == "SKIP"
    quote.update(start=122, spot_time=122)
    assert step(b, 120, quotes={"call": quote, "put": quote}) == "SKIP"
    assert step(b, 180, lower=(0.27, 0.90)) == "SKIP"
    cfg = json.loads(json.dumps(CONFIG))
    cfg["risk_management"]["params"]["min_payout_rate"] = 0.9
    assert step(ContractBook(cfg, 1000, candidate=True, fixed=True), 240) == "SKIP"
    b.balance = 1
    assert step(b, 240) == "SKIP" and b.reason == "stake_inviavel"


def test_empate_e_recovery():
    cfg = json.loads(json.dumps(CONFIG))
    cfg["risk_management"]["recovery"]["enabled"] = True
    b = ContractBook(cfg, 1000.0, candidate=True, fixed=False)
    for t in (60, 120, 180, 240, 300, 360):
        assert step(
            b,
            t,
            p=(0.5, 0.5),
            side="PUT",
            quotes={
                side: {"spot": 100, "spot_time": t + 2, "start": t + 2, "expiry": t + 62, "ask": 1, "payout": 2.2}
                for side in ("call", "put")
            },
        ) in {"TRADE", "VIRTUAL"}
        assert b.pending.direction == "PUT"
        if t == 360:
            assert 5 < b.pending.stake <= 9.95
        b.settle(ticks(t))


def test_referencia_respeita_veto_previo_sem_alterar_o_candidato():
    ref = book(candidate=False)
    ref.losses = 2
    assert step(ref, 60, reference_veto="filtro_tecnico") == "SKIP"
    assert ref.reason == "filtro_tecnico" and ref.pending is None and ref.losses == 2
    assert step(ref, 120) == "TRADE"
    candidate = book()
    candidate.losses = 2
    assert step(candidate, 60, reference_veto="filtro_tecnico") == "TRADE"


def test_replay_sincroniza_gate_observado_apenas_para_referencia():
    ref = book(candidate=False)
    ref.losses = 1
    assert step(ref, 60, demo_losses=2) == "TRADE"
    assert ref.pending is not None and ref.pending.stake == 5
    candidate = book()
    candidate.losses = 1
    assert step(candidate, 60, demo_losses=2) == "VIRTUAL"


@pytest.mark.parametrize(
    ("score", "spot", "reason"),
    [
        ((0.50, 0.50), 100, "demo_corte_leve"),
        ((0.53, 0.47), 100, "breakeven_payout"),
        ((0.70, 0.30), 99, "derrapagem_adversa"),
    ],
)
def test_referencia_detalha_o_veto_com_gate_liberado(score, spot, reason):
    ref = book(candidate=False)
    assert step(ref, 60, score=score, spot=spot, demo_losses=2) == "SKIP"
    assert ref.reason == reason
    assert ref.side_vetoes == {"CALL": reason}


@pytest.mark.parametrize(("candidate", "fixed"), [(False, False), (False, True), (True, False)])
def test_snapshot_financeiro_corrige_apenas_a_stake_da_referencia(candidate, fixed):
    cfg = json.loads(json.dumps(CONFIG))
    cfg["risk_management"]["recovery"]["enabled"] = True
    sim = ContractBook(cfg, 1000.0, candidate=candidate, fixed=fixed)
    sim.balance = 9544.46
    sim.restore(dict(sim.to_dict(), debt=103.17, trades=4, losses=2))
    quote = {"spot": 4944.807, "spot_time": 66, "start": 67, "expiry": 127, "ask": 1, "payout": 1.78}
    kwargs = {
        "p": (0.57235, 0.42765),
        "score": (0.57235, 0.42765),
        "delay": 7,
        "close": 4944.807,
        "quotes": {"call": quote, "put": quote},
    }
    baseline = ContractBook(cfg, 1000.0, candidate=candidate, fixed=fixed)
    baseline.restore(sim.to_dict())
    assert step(baseline, 60, **kwargs) == "TRADE"
    assert baseline.pending is not None
    assert step(sim, 60, demo_sizing=(9000.0, 50.0, False), **kwargs) == "TRADE"
    assert sim.pending is not None
    if not candidate and not fixed:
        assert baseline.pending.stake == 90.0
        assert sim.pending.stake != 90.0
    else:
        assert sim.pending.stake == baseline.pending.stake
