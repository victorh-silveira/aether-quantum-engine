"""Reprodução das 69 decisões demo e confirmação independente por ciclo M1."""

from collections import Counter

import pytest

from src.domain.services.contract_report import report


def trade(win, pnl, score=0.6):
    return {"side": "CALL", "win": win, "pnl": pnl, "fixed": pnl, "score": score, "latency": 1, "stake": 1}


SKIP = {"side": None, "pnl": 0, "fixed": 0}
CONFIG = {
    "days": 1,
    "gap_days": 1,
    "replicas": 40,
    "seed": 1729,
    "min_coverage": 0.9,
    "min_frequency": 0.9,
    "formal_support": True,
}


def sample():
    return [
        {
            "epoch": start + i * 60,
            "candidate": trade(win=True, pnl=0.8) if i < 9 else SKIP,
            "reference": trade(win=False, pnl=-1) if i < 10 else SKIP,
        }
        for start in [0, 172800]
        for i in range(1440)
    ]


def test_reproduzir_demo():
    """Confere os vetos, acertos de vela, compras e resultados oficiais das 69 decisões."""
    lados = "PPPPCPPPCCCPCCPCPCCPCPPCPCPPCCPPPPCCCPCCCCCCCCCCCCCCCCCCCCCCCCPCPCCCC"
    eventos = "vvvvvvbbdddddbbbtvvvvvvvbbbbbdbbtvvvvvtvvvvvvvvvvtvvvvvvbbbsbtvvvbbst"
    precos = [
        529,
        488,
        506,
        485,
        476,
        445,
        452,
        532,
        479,
        337,
        385,
        389,
        295,
        345,
        302,
        391,
        380,
        532,
        582,
        554,
        537,
        555,
        542,
        658,
        596,
        455,
        467,
        391,
        480,
        502,
        487,
        431,
        298,
        255,
        335,
        390,
        392,
        367,
        399,
        506,
        521,
        474,
        584,
        653,
        690,
        727,
        674,
        843,
        823,
        770,
        670,
        694,
        747,
        697,
        720,
        709,
        649,
        740,
        712,
        721,
        857,
        930,
        793,
        779,
        718,
        885,
        935,
        1023,
        1128,
    ]
    assert len(precos) == len(lados) == len(eventos) == 69
    assert Counter(eventos) == {"v": 37, "b": 18, "d": 6, "s": 2, "t": 6}
    acertos = Counter(eventos[i] for i in range(68) if (precos[i + 1] > precos[i]) == (lados[i] == "C"))
    assert acertos == {"v": 19, "b": 12, "d": 4, "s": 2, "t": 2}
    resultados = {17: -49.96, 33: 44.43, 39: 44.61, 50: -50.16, 62: -57.04, 69: -93.30}
    rows = []
    for i, evento in enumerate(eventos, start=1):
        item = SKIP
        if evento == "t":
            pnl = resultados[i]
            item = dict(trade(pnl > 0, pnl, None), side="CALL" if lados[i - 1] == "C" else "PUT")
        rows.append({"epoch": 60 * i, "reference": item, "candidate": SKIP})
    resumo = report(rows, 0, {})
    assert resumo["status"] == "inconclusivo"
    demo = resumo["windows"][0]["reference"]
    assert demo["pnl"] == pytest.approx(-161.42)
    assert demo["by_side"]["CALL"]["wins"] == 1
    assert demo["by_side"]["PUT"]["entries"] == 2


def test_duas_janelas():
    rows = sample()
    assert report(rows[:-1], 0, CONFIG)["status"] == "inconclusivo"
    valid = report(rows, 0, CONFIG)
    assert valid == report(rows, 0, CONFIG)
    assert valid["status"] == "aprovado_demo_controlada"
    assert not valid["automatic_promotion"]
    rows[1440]["candidate"] = SKIP
    assert report(rows, 0, CONFIG)["status"] == "reprovado"
    assert report(rows[:1440], 0, CONFIG)["status"] == "inconclusivo"


def test_lacunas():
    rows = sample()
    assert report(rows, 0, dict(CONFIG, formal_support=False))["status"] == "inconclusivo"
    rows[0]["reference"] = trade(None, 0)
    rows[1]["reference"] = trade(None, None)
    assert report(rows, 0, CONFIG)["windows"][0]["reference"]["refunds"] == 1
    rows[0]["candidate"] = dict(trade(win=True, pnl=0.75), settled_at=172800)
    assert report(rows, 0, CONFIG)["overlap"]
    with pytest.raises(ValueError):
        report(rows * 2, 0, CONFIG)
    rows[0]["candidate"]["pnl"] = float("nan")
    with pytest.raises(ValueError):
        report(rows, 0, CONFIG)


def test_suporte():
    from src.domain.services.contract_report import audit_contracts

    rows = [
        {
            "contract_id": i,
            "entry_time": i * 86400 + 62,
            "signal_epoch": i * 86400,
            "side": "CALL",
            "score": 0.61,
            "win": True,
            "simulated_win": True,
            "study_id": "formal",
        }
        for i in range(200)
    ]
    assert audit_contracts(rows + rows)["supported_bins"] == ["formal:CALL:0.60"]
    assert not audit_contracts(rows[:199])["supported_bins"]
    assert not audit_contracts([dict(r, study_id="demo-live") for r in rows])["supported_bins"]


def test_protocolo_completo():
    """Avalia os dois blocos completos e a purga de um dia independente da cobertura."""
    with pytest.raises(ValueError):
        report([], 0, {"gap_days": 0})
    rows = sample()[:1440]
    dias = [dict(r, epoch=r["epoch"] + day * 86400) for day in range(57) for r in rows]
    assert report(dias, 0, {"formal_support": True})["status"] == "aprovado_demo_controlada"


def test_retorno_pareado_insuficiente():
    """Recusa ganho agregado quando um dos dias destrói a vantagem."""
    dias = []
    for dia in (0, 1, 3, 4):
        for minuto in range(1440):
            referencia = trade(win=False, pnl=-1)
            candidato = trade(win=True, pnl=0.8) if dia % 2 == 0 else trade(win=False, pnl=-0.5)
            dias.append({"epoch": dia * 86400 + minuto * 60, "reference": referencia, "candidate": candidato})
    valor = report(dias, 0, {**CONFIG, "days": 2})
    assert valor["status"] == "reprovado"
    for janela in valor["windows"]:
        assert janela["candidate"]["pnl"] > 0
        assert janela["intervals"]["pnl"][0] < 0
        assert janela["intervals"]["pnl_delta"][0] > 0


def test_sem_apoio_ou_sem_cobertura():
    """Recusa aprovação com segunda janela incompleta ou sem calibração formal."""
    rows = sample()
    resultado = report(rows, 0, {**CONFIG, "formal_support": False})
    assert resultado["simulation_status"] == "aprovado_demo_controlada"
    assert resultado["status"] == "inconclusivo"
    assert report(rows[145:], 0, CONFIG)["status"] == "inconclusivo"


def test_fim_da_primeira_janela_nao_e_validado_pela_segunda():
    rows = sample()
    result = report(rows[:1439] + rows[1440:], 0, CONFIG)
    assert result["windows"][0]["coverage"] > 0.99
    assert result["windows"][0]["status"] == "inconclusivo"
    assert result["windows"][1]["status"] == "aprovado_demo_controlada"
