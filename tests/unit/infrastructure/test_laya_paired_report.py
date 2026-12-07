"""Verifica o relatório pareado, a grade causal, a conciliação e os blocos de dias."""

import json

import numpy as np
import polars as pl
import pytest

from tools.laya_paired_report import VARIANTS, outcomes, read_contracts, read_signals, report
from tools.laya_paired_statistics import DaySamples, Trades, drawdown, paired


def _input_files(tmp_path):
    """Monta dois dias com vinte e cinco minutos previstos e uma compra conciliada."""
    start = 86400 - 2 * 300
    end = start + 5 * 300
    prices = [100] * 250 + [101, 101, 100, 101, 102]
    epochs = list(range(start - 250 * 300, end, 300))
    candles = tmp_path / "bars.parquet"
    pl.DataFrame(
        {
            "symbol": ["R_10"] * len(prices),
            "granularity": [300] * len(prices),
            "epoch": epochs,
            **dict.fromkeys(("open", "high", "low", "close"), prices),
        }
    ).write_parquet(candles)
    rows = []
    for index, epoch in enumerate(range(start, end, 300)):
        for name in VARIANTS:
            rows.append(
                {
                    "variant": name,
                    "epoch": epoch,
                    "direction": "PUT" if name == "curta" and index == 0 else "CALL",
                    "probability": 0.6 if index < 4 else 0.55,
                    "skip_base": False,
                    "skip_full": index in (0, 1),
                }
            )
    predictions = tmp_path / "decisions.jsonl"
    predictions.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    contracts = tmp_path / "contracts.json"
    contracts.write_text(
        json.dumps(
            [
                {
                    "epoch": start,
                    "direction": "CALL",
                    "buy_price": 10,
                    "payout": 19,
                    "profit": 9,
                    "entry_tick": 100,
                    "exit_tick": 101,
                },
                {
                    "epoch": start + 300,
                    "direction": "CALL",
                    "buy_price": 20,
                    "payout": 35,
                    "profit": -20,
                    "entry_tick": 101,
                    "exit_tick": 101,
                },
                {
                    "epoch": start + 900,
                    "direction": "CALL",
                    "buy_price": 10,
                    "payout": 17,
                    "profit": 7,
                    "entry_tick": 100,
                    "exit_tick": 101,
                },
            ]
        ),
        encoding="utf-8",
    )
    return predictions, candles, contracts, start, end


def test_report_scores_policies_and_partial_broker_coverage(tmp_path):
    """Um empate perde, o payout baixo veta e lados sem compra têm cobertura desconhecida."""
    files = _input_files(tmp_path)
    result = report(*files)
    assert result["ciclos_na_grade"] == result["ciclos_elegiveis"] == 5
    variant = result["variantes"]["v4"]
    sim = variant["simulacao_m5"]["politicas"]["base"]
    assert (sim["wins"], sim["losses"], sim["rejeitados_payout_ou_edge"]) == (2, 2, 1)
    assert sim["retorno_unitario_por_aposta"] == pytest.approx((2 * 0.78 - 2) / 4)
    assert sim["retorno_unitario_por_ciclo_observado"] == pytest.approx((2 * 0.78 - 2) / 5)
    assert sim["drawdown_unidades"] == pytest.approx(2)
    assert variant["simulacao_m5"]["retirados_pelos_tres_vetos"]["wins"] == 1
    assert variant["simulacao_m5"]["retirados_pelos_tres_vetos"]["losses"] == 1
    real = variant["contratos_conciliados"]["politicas"]["base"]
    assert (real["ciclos_observados"], real["sem_cotacao_comprovada"], real["rejeitados_payout_ou_edge"]) == (3, 2, 1)
    assert real["pnl_nas_stakes_de_origem"] == -11
    assert real["retorno_unitario_por_aposta"] == pytest.approx(-0.05)
    assert real["retorno_sobre_capital_apostado"] == pytest.approx(-11 / 30)
    assert real["calibracao_das_apostas"]["[0.6,0.65)"]["taxa_acerto"] == 0.5
    matched = result["comparacoes_pareadas"]["curta_menos_v4"]["contratos_conciliados"]["base"]
    assert (matched["ciclos_comuns"], matched["apostas_direita"], matched["apostas_esquerda"]) == (2, 1, 1)
    assert matched["diferencas"]["retorno_unitario_por_aposta"]["estimativa"] == 0
    sim_diff = result["comparacoes_pareadas"]["curta_menos_v4"]["simulacao_m5"]["base"]
    assert sim_diff["diferencas"]["retorno_unitario_por_ciclo_observado"]["estimativa"] == pytest.approx(-1.78 / 5)
    # A série amostral de dois dias inclui réplicas que repetem apenas um dos dias.
    assert sim_diff["diferencas"]["retorno_unitario_por_ciclo_observado"]["ic95"] == pytest.approx([-1.78 / 2, 0])
    json.dumps(result, allow_nan=False)


def test_report_preserves_missing_performance(tmp_path):
    """O retorno de contratos permanece indefinido sem nenhuma compra conciliada."""
    predictions, candles, contracts, start, end = _input_files(tmp_path)
    contracts.write_text("[]", encoding="utf-8")
    result = report(predictions, candles, contracts, start, end)
    real = result["variantes"]["v4"]["contratos_conciliados"]["politicas"]["base"]
    assert (real["ciclos_observados"], real["sem_cotacao_comprovada"]) == (0, 5)
    assert real["drawdown_unidades"] is real["pnl_unidades"] is real["retorno_unitario_por_ciclo_observado"] is None
    assert all(x is None for x in real["ic95"].values())


def test_report_requires_all_eligible_cycles(tmp_path):
    """Recusa pares faltantes ou duplicados e ignora janelas de warmup incompletas."""
    predictions, candles, _, start, end = _input_files(tmp_path)
    labels = outcomes(candles, start - 300, end)
    assert list(labels) == list(range(start, end, 300))
    rows = predictions.read_text(encoding="utf-8").splitlines()
    predictions.write_text("\n".join(rows[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="incompletos"):
        read_signals(predictions, labels)
    predictions.write_text("\n".join(rows + rows[:1]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicado"):
        read_signals(predictions, labels)


def test_report_rejects_uncertain_settlement(tmp_path):
    """Ticks incompatíveis e múltiplos contratos impedem atribuição financeira."""
    _, _, contracts, start, end = _input_files(tmp_path)
    rows = json.loads(contracts.read_text(encoding="utf-8"))
    contracts.write_text(json.dumps(rows + rows[:1]), encoding="utf-8")
    with pytest.raises(ValueError, match="Mais de um contrato"):
        read_contracts(contracts, start, end)
    rows[0]["profit"] = -10
    contracts.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Liquidação e ticks"):
        read_contracts(contracts, start, end)


def test_bootstrap_reconstructs_drawdowns_and_pairs_by_day():
    """Repetir dias com reposição preserva extremos intradia inclusive entre blocos."""
    epochs = [0, 300, 86400, 86700, 172800, 173100]
    days = DaySamples.build(epochs, 0, 259200)
    ret = np.asarray([3.0, -2.0, -1.0, -1.0, 3.0, -1.0])
    point, replicas = drawdown(ret, days)
    assert point == 4.0
    for index in range(30):
        path = ret.reshape(3, 2)[days.order[index]].ravel()
        equity = np.r_[0.0, np.cumsum(path)]
        assert replicas[index] == (np.maximum.accumulate(equity) - equity).max()
    mask = np.ones(len(ret), dtype=bool)
    portfolio = Trades(mask, mask, ret > 0, np.repeat(0.6, len(ret)), np.ones(len(ret)), ret)
    comparison = paired(portfolio, portfolio, days)
    assert comparison["diferencas"]["drawdown_unidades"]["ic95"] == [0.0, 0.0]
