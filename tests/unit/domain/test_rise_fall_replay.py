"""Reprodução financeira dos contratos conciliados do R_10 em M1."""

import json

from src.domain.risk.laya_stake import demo_stake_sizing
from src.domain.risk.risk_manager import RiskManager
from src.shared.paths import repo_path


CONTRATOS = (
    (9, "PUT", 0.5623, 55.09, 98.19, True),
    (42, "CALL", 0.5683, 55.30, 98.58, False),
    (48, "CALL", 0.5877, 125.68, 224.04, True),
    (61, "PUT", 0.6051, 55.76, 99.39, True),
    (87, "CALL", 0.5720, 55.73, 99.35, False),
    (101, "CALL", 0.5828, 126.68, 225.82, False),
    (123, "PUT", 0.5819, 287.95, 513.25, False),
    (150, "CALL", 0.5649, 327.17, 583.22, False),
    (169, "PUT", 0.5969, 357.01, 636.35, False),
)


def reproduzir(perfil: str):
    """Mantém direção e taxa observadas para isolar o efeito da exposição."""
    config = json.loads(repo_path("config", "settings.json").read_text())["risk_management"]
    config["sizing"] = {"mode": "kelly_selective"}
    config["recovery"]["enabled"] = True
    gestor = RiskManager(config)
    gestor.reset_session(11016.10)
    entradas = []
    queda = 0.0
    for ciclo, lado, score, custo, premio, venceu in CONTRATOS:
        saldo = round(gestor.initial_bankroll + gestor.total_session_profit, 2)
        taxa = premio / custo - 1
        stake = custo if perfil == "observado" else 55.09
        if perfil == "adaptativo":
            stake = demo_stake_sizing(
                saldo,
                taxa,
                config,
                "demo_probe",
                score,
                1.0,
                pending_loss=gestor.pending_loss,
                initial=not entradas,
            ).stake
            assert stake > 0
        pnl = round(stake * taxa, 2) if venceu else -stake
        gestor.on_trade_settled(ciclo, pnl)
        entradas.append((ciclo, lado, stake, pnl))
        queda = max(
            queda,
            (gestor.peak_session_profit - gestor.total_session_profit)
            / (gestor.initial_bankroll + gestor.peak_session_profit),
        )
    return entradas, round(gestor.total_session_profit, 2), round(100 * queda, 2)


def test_exposicao_sem_stop_loss():
    """Distingue a economia de risco da capacidade de acertar a direção."""
    observado, resultado, queda = reproduzir("observado")
    assert (resultado, queda) == (-1024.75, 10.36)
    assert reproduzir("fixo")[1:] == (-201.22, 2.48)
    adaptativo, resultado, queda = reproduzir("adaptativo")
    assert (resultado, queda) == (-308.97, 3.56)
    assert [item[0] for item in adaptativo] == [9, 42, 48, 61, 87, 101, 123, 150, 169]
    assert [item[3] > 0 for item in adaptativo] == [item[3] > 0 for item in observado]
    assert adaptativo[2][2] == 62.84
