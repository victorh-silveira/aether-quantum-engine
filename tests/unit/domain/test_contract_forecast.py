"""Isolamento temporal do modelo contratual M1."""

from statistics import fmean

import pytest

from src.domain.contract_forecast import contract_features, fit_contract


def test_causalidade():
    """Não deixa o tick seguinte contaminar as variáveis."""
    args = (0.6, 0.4, {"atr_14": 2}, 100, 101, 3)
    ticks = [(0, 100), (2, 101), (4, 99)]
    x = contract_features(*args, ticks, 4)
    assert x == contract_features(*args, [*ticks, (5, 999)], 4)
    assert x != contract_features(*args, ticks, 2)
    for sample in [[], ticks[::-1]]:
        with pytest.raises(ValueError):
            contract_features(*args, sample, 4)
    with pytest.raises(ValueError):
        contract_features(0.6, 0.4, {"atr_14": 0}, 100, 101, 3, ticks, 4)
    with pytest.raises(ValueError):
        contract_features(float("nan"), 0.4, {"atr_14": 1}, 100, 101, 3, ticks, 4)


def test_contract_features_and_neutral_analysis_canonical_keys():
    """Aceita chaves canonicas do FeatureVector sem KeyError de chaves legadas."""
    from src.domain.features.schema import CANONICAL_FEATURE_ORDER
    from src.infrastructure.inference.laya_rubric import neutral_analysis

    canonical = dict.fromkeys(CANONICAL_FEATURE_ORDER, 1.5)
    canonical["atr_8"] = 2.0
    ticks = [(0, 100.0), (2, 101.0), (4, 99.0)]
    x = contract_features(0.6, 0.4, canonical, 100.0, 101.0, 3.0, ticks, 4)
    assert len(x) == 22
    text = neutral_analysis(canonical)
    assert "atr_8=2.000" in text
    assert "rsi_10=1.500" in text
    assert "atr_14=" not in neutral_analysis({"atr_8": 2.0})
    assert "atr_14=1.250" in neutral_analysis({"atr_14": 1.25})


def test_cronologia():
    """Rejeita amostras ainda abertas e repetições."""
    x = (0.6, 0.4, 0.1, 0.2)
    a, b = (60, x, 1), (120, x, 0)
    for rows in [[], [a, a], [a, (110, x, 0)], [a, b], [a, (90, x, 2)]]:
        with pytest.raises(ValueError):
            fit_contract(rows, 180)
    model = fit_contract([a, (121, x, 0)], 182)
    assert model(x)["lower"] == (0, 0)
    assert "laya_calibrated" not in model(x)


def test_calibracao():
    """Reserva o bloco final para mensurar probabilidades de vitória."""
    x = (0.6, 0.4, 0.1, 0.2)
    rows = [(i * 86400, x, (1, 1, -1, 0)[i % 4]) for i in range(800)]
    model = fit_contract(rows, 800 * 86400)
    forecast = model(x)
    assert set(model.metrics) == {"laya", "laya_calibrated", "logistic_l2", "gaussian_nb", "no_laya"}
    assert sum(forecast["logistic_l2"]) < 1
    assert 0 < forecast["lower"][1] < forecast["lower"][0] < 0.5


def test_rotulos_da_validacao_nao_reajustam_call_nem_put():
    """Rótulos sintéticos afetam a avaliação e os limites, mas não os scores ajustados."""
    x = (0.64, 0.36, 0.1, 0.2)
    day = 86400
    treino = [(i * day, x, 1 if i % 2 else -1) for i in range(200)]
    cauda_call = [(i * day, x, 1) for i in range(200, 400)]
    cauda_put = [(t, features, -1) for t, features, _ in cauda_call]
    call = fit_contract(treino + cauda_call, 400 * day)
    put = fit_contract(treino + cauda_put, 400 * day)
    assert call(x)["laya_calibrated"] == put(x)["laya_calibrated"]
    assert call(x)["logistic_l2"] == put(x)["logistic_l2"]
    assert call.metrics["laya"] == pytest.approx(((0.64 - 1) ** 2, 0.36**2))
    assert put.metrics["laya"] == pytest.approx((0.64**2, (0.36 - 1) ** 2))
    assert call(x)["lower"][0] > 0 and call(x)["lower"][1] == pytest.approx(0)
    assert put(x)["lower"][0] == pytest.approx(0) and put(x)["lower"][1] > 0


def test_liquidacao_na_fronteira_da_validacao_fica_fora_do_ajuste():
    """Uma liquidação simultânea ao início da validação é descartada na purga."""
    x = (0.64, 0.36, 0.1, 0.2)
    treino = [(60, x, 1), (120, x, -1)]
    validacao = [(240, x, 1), (360, x, -1), (480, x, 0)]
    primeiro = fit_contract([*treino, (180, x, 1), *validacao], 541)
    segundo = fit_contract([*treino, (180, (0.01, 0.99, 999.0, -999.0), -1), *validacao], 541)
    assert primeiro(x) == segundo(x)
    assert primeiro.metrics == segundo.metrics


def _brier_confirmatorio_sintetico():
    """Calcula Brier nas duas janelas sem ajustar o modelo aos seus rótulos."""
    dia = 86400
    corte = 28 * dia
    tamanho = 28 * dia
    entradas = ((0.8, 0.2, 0.1, 0.2), (0.2, 0.8, 0.1, 0.2))

    def amostra(i, sucessos, empates):
        lado = i % 2
        fase = (i // 2) % 20
        direcao = 1 if lado == 0 else -1
        y = direcao if fase < sucessos else 0 if fase < sucessos + empates else -direcao
        return entradas[lado], y

    treino = [(d * dia + m * 60, *amostra(m, 12, 2)) for d in range(28) for m in range(40)]
    modelo = fit_contract(treino, corte)
    congelado = {x: modelo(x) for x in entradas}
    resultados = []
    for inicio, sucessos, empates in ((corte, 12, 2), (corte + tamanho + dia, 18, 0)):
        erros = {nome: [[], []] for nome in ("laya", "laya_calibrated")}
        for i, instante in enumerate(range(inicio, inicio + tamanho, 60)):
            x, y = amostra(i, sucessos, empates)
            assert instante > treino[-1][0] + 60
            previsao = modelo(x)
            assert previsao == congelado[x]
            for nome, lados in erros.items():
                call, put = previsao[nome]
                lados[0].append((call - (y == 1)) ** 2)
                lados[1].append((put - (y == -1)) ** 2)
        assert len(erros["laya"][0]) == 40320
        resultados.append({nome: tuple(fmean(lado) for lado in lados) for nome, lados in erros.items()})
    return resultados


def test_brier_bruto_e_calibrado_em_duas_janelas_sinteticas():
    """Compara as mesmas observações e confirma que o modelo permanece congelado."""
    estavel, mudanca = _brier_confirmatorio_sintetico()
    for bruto, calibrado in zip(estavel["laya"], estavel["laya_calibrated"], strict=True):
        assert calibrado < bruto
    for bruto, calibrado in zip(mudanca["laya"], mudanca["laya_calibrated"], strict=True):
        assert calibrado > bruto
