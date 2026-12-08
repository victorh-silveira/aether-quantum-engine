"""Exercita observação de propostas, ticks e diagnóstico do primeiro contraimpulso."""

import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tools.laya_shadow import prices, request_quote, resolve_ticks, scenario, settle, without_keltner
from tools.laya_shadow_report import COHORT, CROSSOVER, summarize


@pytest.mark.asyncio
async def test_quote_only_and_economic_fields(monkeypatch):
    """O caminho de cotação encaminha somente proposal e recusa buy."""
    monkeypatch.setattr("tools.laya_shadow.time.time", lambda: 303.0)
    sample = {"ask_price": "10", "payout": "17.80", "spot": 5000, "spot_time": 302}
    ws = SimpleNamespace(send=AsyncMock(return_value={"proposal": sample}))
    request = {"proposal": 1, "contract_type": "PUT"}
    quote = await request_quote(ws, request, 300, 315)
    ws.send.assert_awaited_once_with(request, timeout=12)
    assert quote["status"] == "ok"
    assert quote["proxy_start_epoch"] == 303
    assert quote["break_even"] == pytest.approx(1 / 1.78)
    with pytest.raises(ValueError, match="exclusivamente"):
        await request_quote(ws, {"proposal": 1, "buy": "contrato"}, 300, 315)
    assert ws.send.await_count == 1
    assert prices({**sample, "ask_price": "NaN"}) is None
    assert prices({**sample, "spot_time": None}) is None


@pytest.mark.asyncio
async def test_settlement_uses_quote_response_clock(monkeypatch):
    """Um tick anterior ao fim da decisão e da cotação não pode ser a entrada."""
    monkeypatch.setattr("tools.laya_shadow.time.time", lambda: 1000)
    ws = SimpleNamespace(
        send=AsyncMock(return_value={"history": {"times": [300, 302, 304, 602], "prices": [20, 18, 9, 10]}})
    )
    stream = StringIO()
    await settle(ws, 300, {"CALL": {"status": "ok", "spot_epoch": 300, "proxy_start_epoch": 303}}, stream)
    request = ws.send.await_args.args[0]
    assert (request["start"], request["end"]) == (303, 603)
    result = json.loads(stream.getvalue())
    assert (result["entry_epoch"], result["exit_epoch"], result["win"]) == (304, 602, True)


@pytest.mark.asyncio
async def test_late_quote_is_not_usable(monkeypatch):
    """Uma cotação que retorna após a janela é registrada, sem liquidação proxy."""
    now = iter((310.2, 315.2))
    monkeypatch.setattr("tools.laya_shadow.time.time", lambda: next(now))
    sample = {"ask_price": "10", "payout": "17.80", "spot": 5000, "spot_time": 312}
    ws = SimpleNamespace(send=AsyncMock(return_value={"proposal": sample}))
    quote = await request_quote(ws, {"proposal": 1}, 300, 315)
    assert quote["status"] == "fora_da_janela"


def test_tick_endpoint_requires_temporal_coverage():
    """Ticks anteriores à proposta e posteriores à expiração jamais entram no resultado."""
    history = {"times": [600, 302, 300, 602], "prices": [8.0, 10.0, 9.0, 12.0]}
    assert resolve_ticks(history, 300) == {"entry": 10, "entry_epoch": 302, "exit": 8, "exit_epoch": 600}
    assert resolve_ticks({"times": [306, 600], "prices": [10, 8]}, 300) is None
    assert resolve_ticks({"times": [302, 594], "prices": [10, 8]}, 300) is None


@pytest.mark.parametrize("side,sign", [("PUT", -1), ("CALL", 1)])
def test_first_countertrend_is_symmetric(side, sign):
    """Classifica a hipótese em ambos os lados e exige a primeira vela."""
    state = SimpleNamespace(streak=sign, ema_spread_atr=-3 * sign, adx_14=52, di_diff_14=-30 * sign)
    assert scenario(state, side)
    state.streak *= 2
    assert not scenario(state, side)


def test_report_preserves_correct_skip_and_losing_purchase_proxy(tmp_path):
    """Cotações compartilhadas permitem comparar a direção mesmo quando houve veto."""
    quote = {"status": "ok", "ask": 10, "payout": 17.80, "spot": 5000, "break_even": 10 / 17.80}
    events = [
        {
            "event": "manifest",
            "mode": "demo_shadow",
            "min_payout": 0.75,
            "slippage_atr": 0.18,
            "policy": {"min_probability": 0.558},
        }
    ]
    for epoch, won, probability in ((300, True, 0.5198), (600, False, 0.5737)):
        events.extend(
            [
                {
                    "event": "cycle",
                    "epoch": epoch,
                    "status": "ok",
                    "quotes": {"PUT": quote},
                    "features": {"close": 5000, "atr": 2},
                    "signals": [
                        {
                            "variant": v,
                            "direction": "PUT",
                            "probability": probability,
                            "skip_full": won,
                            "decisao_na_janela": True,
                            COHORT: not won,
                        }
                        for v in ("v4", "curta")
                    ],
                },
                {"event": "outcome", "epoch": epoch, "direction": "PUT", "status": "proxy_ticks", "win": won},
            ]
        )
    path = tmp_path / "observacao.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in events), encoding="utf-8")
    result = summarize(path)
    variant = result["variantes"]["curta"]
    assert variant["geral"]["acertos_dos_skips_observados"] == 1
    assert variant["geral"]["losses"] == 1
    assert variant[COHORT]["ciclos_observados"] == 1
    assert variant[CROSSOVER]["losses"] == 1
    assert variant[COHORT]["retorno_unitario_por_aposta"] == -1.0
    assert result["curta_menos_v4"]["geral"]["ciclos_comuns"] == 2
    delta = variant["efeito_de_veto_experimental"][CROSSOVER]["diferencas"]["retorno_unitario_por_ciclo_observado"]
    assert delta["estimativa"] == 0.5
    assert delta["ic95"] is None


def test_keltner_ablation_preserves_other_policy_values():
    """A hipótese altera uma única chave sem modificar o original."""
    settings = {"laya": {"skip_policy": {"max_keltner_pct_b": 1.12, "min_probability": 0.558}}}
    candidate = without_keltner(settings)
    assert candidate["laya"]["skip_policy"] == {"max_keltner_pct_b": 0.0, "min_probability": 0.558}
    assert settings["laya"]["skip_policy"]["max_keltner_pct_b"] == 1.12


def test_keltner_report_keeps_quote_and_other_filters_identical(tmp_path):
    """Conta um WIN, um LOSS e uma cotação ausente, deixando os demais vetos ativos."""
    quote = {"status": "ok", "ask": 10, "payout": 17.80, "spot": 5000, "break_even": 10 / 17.80}
    events = [
        {
            "event": "manifest",
            "mode": "demo_shadow",
            "variants": ["atual"],
            "experiment": "keltner_isolado",
            "min_payout": 0.75,
            "slippage_atr": 0.18,
            "policy": {"min_probability": 0.558},
        }
    ]
    for epoch, other_skip, win, priced in (
        (300, False, True, True),
        (600, False, False, True),
        (900, True, True, True),
        (1200, False, True, False),
    ):
        events.append(
            {
                "event": "cycle",
                "epoch": epoch,
                "quotes": {"PUT": quote if priced else {"status": "atraso"}},
                "features": {"close": 5000, "atr": 2},
                "signals": [
                    {
                        "variant": "atual",
                        "direction": "PUT",
                        "probability": 0.59,
                        "decisao_na_janela": True,
                        "skip_full": True,
                        "skip_sem_keltner": other_skip,
                        COHORT: False,
                    }
                ],
            }
        )
        if priced:
            events.append({"event": "outcome", "epoch": epoch, "direction": "PUT", "status": "proxy_ticks", "win": win})
    path = tmp_path / "keltner.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in events), encoding="utf-8")
    effect = summarize(path)["variantes"]["atual"]["keltner_isolado"]
    assert effect["candidatos_liberados_pela_politica"] == 3
    assert effect["candidatos_sem_cotacao_ou_ticks"] == 1
    assert effect["wins_liberados"] == effect["losses_liberados"] == 1
    assert effect["pnl_incremental_unidades"] == pytest.approx(-0.22)
