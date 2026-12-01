"""Verifica causalidade e aprovação do replay de SKIP."""

from argparse import Namespace
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from tools import laya_skip_replay
from tools.laya_skip_replay import BASELINE, Observation, compare_directions, minority_score, passes, score, windows


def _bars(count: int) -> list[Candle]:
    """Monta uma série M5 ordenada com fechamento crescente."""
    return [
        Candle("R_10", 100 + i, 102 + i, 99 + i, 101 + i, datetime.fromtimestamp(i * 300, tz=UTC), i * 300)
        for i in range(count)
    ]


def test_windows_keep_targets_inside_each_period_and_exclude_gaps() -> None:
    """A seleção não usa o alvo da fronteira e lacunas invalidam a janela."""
    bars = _bars(125)
    split = 122 * 300
    selection = list(windows(bars, 120 * 300, split))
    test = list(windows(bars, split, 126 * 300))
    assert [(window[-1].epoch, following) for window, following in selection] == [(119 * 300, 221)]
    assert [(window[-1].epoch, following) for window, following in test] == [
        (121 * 300, 223),
        (122 * 300, 224),
        (123 * 300, 225),
    ]
    assert not list(windows(bars[:10] + bars[11:], 120 * 300, 126 * 300))


def test_score_tracks_vetoed_results_and_checks_both_payouts() -> None:
    """O replay aplica a política de produção e compara retorno por ciclo."""
    snapshot = compute_indicators(_bars(120))
    accepted = LayaDecision("R_10", TradeDirection.CALL, 0.70, 0.70, 0.30, 0.70, 1.0, {})
    blocked = LayaDecision("R_10", TradeDirection.CALL, 0.55, 0.55, 0.45, 0.55, 1.0, {})
    observations = [
        Observation(snapshot, accepted, "CALL"),
        Observation(snapshot, accepted, "CALL"),
        Observation(snapshot, accepted, "EMPATE"),
        Observation(snapshot, blocked, "PUT"),
        Observation(snapshot, blocked, "PUT"),
        Observation(snapshot, blocked, "CALL"),
    ]
    reference = score(observations, BASELINE)
    candidate = score(observations, {"enabled": True, "min_probability": 0.60})
    edge_candidate = score(observations, BASELINE, edge_at_payout=0.78)

    assert candidate["empates"] == 1
    assert edge_candidate["aceitos"] == 3
    assert edge_candidate["vetos"] == {"edge_negativo": {"acertos_vetados": 1, "erros_evitados": 2}}
    assert candidate["vetos"] == {"prob_abaixo_minimo": {"acertos_vetados": 1, "erros_evitados": 2}}
    assert candidate["retencao"] == 0.50
    assert candidate["retorno_por_ciclo"][0.75] == pytest.approx(0.5 / 6)
    assert passes(candidate, reference)
    assert not passes(candidate, candidate)
    assert not passes({**candidate, "retencao": 0.49}, reference)
    assert not passes({**candidate, "retorno_por_ciclo": {0.75: 0.0, 0.78: 0.25}}, reference)


def test_selective_veto_only_blocks_lower_band_inversion() -> None:
    """O veto preserva a inversão superior e as decisões sem inversão."""
    snapshot = compute_indicators(_bars(120))
    call = LayaDecision("R_10", TradeDirection.CALL, 0.51, 0.51, 0.49, 0.51, 1.0, {})
    put = call.inverted()
    lower = replace(snapshot, bollinger_pct_b=0.05)
    upper = replace(snapshot, bollinger_pct_b=0.95)
    observations = [
        Observation(lower, put, "PUT"),
        Observation(upper, call, "PUT"),
        Observation(lower, call, "CALL"),
    ]
    result = score(observations, BASELINE, threshold=0.05, veto_lower_inversion=True)
    assert (result["wins"], result["losses"], result["skips"]) == (2, 0, 1)
    assert result["vetos"] == {"minoria_inferior_vetada": {"erros_evitados": 1}}
    assert result["inversoes"] == {"CALL->PUT": {"wins": 1}}


@pytest.mark.asyncio
async def test_replay_loads_the_configured_checkpoint(monkeypatch):
    """Vincula a comparação ao modelo usado na operação."""
    config = {
        "laya": {
            "model_id": "base",
            "device": "cuda",
            "context_candles": 7,
            "approved_checkpoint": "local-checkpoint",
        },
        "risk_management": {"kelly": {}},
    }
    bars = _bars(250)
    snap = compute_indicators(bars[:120])
    prediction = LayaDecision("R_10", TradeDirection.CALL, 0.5, 0.5, 0.5, 0.5, 1.0, {})
    observations = [Observation(snap, prediction, outcome) for outcome in ("CALL", "PUT")]
    loader = Mock()
    monkeypatch.setattr(laya_skip_replay, "LayaDecisionAdapter", loader)
    monkeypatch.setattr(laya_skip_replay, "load_settings_json", lambda: config)
    monkeypatch.setattr(laya_skip_replay, "load_candles", lambda _: bars)
    monkeypatch.setattr(laya_skip_replay, "infer", AsyncMock(return_value=observations))
    result = await laya_skip_replay.run(
        Namespace(parquet=Path("candles.parquet"), selection_start=120 * 300, test_start=185 * 300, test_end=251 * 300)
    )
    loader.assert_called_once_with(
        model_id="base", device="cuda", context_candles=7, approved_checkpoint="local-checkpoint"
    )
    assert result["selecao"]["comparacao_direcional"] == compare_directions(observations, {})


def test_comparison_reuses_threshold_and_preserves_ties():
    """A inversão troca os lados sem transformar empate em acerto."""
    snap = compute_indicators(_bars(120))
    prediction = LayaDecision("R_10", TradeDirection.CALL, 0.6, 0.6, 0.4, 0.6, 1.0, {})
    results = compare_directions(
        [Observation(snap, prediction, label) for label in ("CALL", "CALL", "PUT", "EMPATE")],
        {"enabled": True, "min_probability": 0.61},
    )
    assert results["original"]["todos"]["wins"] == 2
    assert results["invertido"]["todos"]["wins"] == 1
    for side in ("original", "invertido"):
        assert results[side]["todos"]["empates"] == 1
        assert results[side]["com_filtros"]["aceitos"] == 0


def test_minority_threshold_includes_exact_margin_and_preserves_tie():
    """Inverte na margem exata de 0,80 pp e mantém o desempate do Laya em 50/50."""
    snap = compute_indicators(_bars(120))
    prediction = LayaDecision("R_10", TradeDirection.CALL, 0.504, 0.504, 0.496, 0.504, 1.0, {})
    exact_tie = LayaDecision("R_10", TradeDirection.CALL, 0.5, 0.5, 0.5, 0.5, 1.0, {})
    observations = [
        Observation(snap, prediction, "PUT"),
        Observation(snap, prediction, "CALL"),
        Observation(snap, exact_tie, "CALL"),
        Observation(snap, prediction, "EMPATE"),
    ]
    result = minority_score(observations, 0.8)
    assert result["inversoes_com_alvo_binario"] == 2
    assert result["acertos_originais"] == result["acertos_regra_minoria"] == 2
    assert minority_score(observations, 0.801)["inversoes_com_alvo_binario"] == 0


@pytest.mark.asyncio
async def test_minority_selects_threshold_before_evaluating_holdout(monkeypatch):
    """Congela a maior margem que melhora a seleção e verifica o teste separado."""
    snap = compute_indicators(_bars(120))
    prediction = LayaDecision("R_10", TradeDirection.CALL, 0.504, 0.504, 0.496, 0.504, 1.0, {})
    success = [Observation(snap, prediction, "PUT")] * 5
    mocked_infer = AsyncMock(side_effect=[success, success])
    monkeypatch.setattr(laya_skip_replay, "infer", mocked_infer)
    result = await laya_skip_replay.compare_minority(None, {}, ["seleção"], ["teste"])
    assert result["candidato"]["limiar_pp"] == 0.8
    assert result["validado"] is True
    assert result["teste"]["p_valor_unilateral"] == pytest.approx(0.03125)
    assert mocked_infer.await_args.args[-1] == ["teste"]
