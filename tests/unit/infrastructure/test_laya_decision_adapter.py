"""Testes unitarios para LayaDecisionAdapter e sanitizacao de settings."""

from __future__ import annotations

import json
import logging
import math
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.inference.laya_decision_adapter import (
    LAYA_RUBRIC_VERSION,
    LayaDecisionAdapter,
    _compact_trading_settings,
    _extract_choice_probs,
    average_symmetric_probs,
    reverse_direction_questions,
    sanitize_settings_context,
)
from src.infrastructure.inference.laya_narrative import build_technical_narrative


@pytest.mark.parametrize(("ema20", "expected"), [(101.0, TradeDirection.CALL), (99.0, TradeDirection.PUT)])
def test_empate_pareado_desempata_pelas_emas(ema20, expected):
    """Mantém o desempate operacional ao combinar duas inferências simétricas."""
    result = {"answers": {"direction": {"probabilities": {"CALL": 0.5, "PUT": 0.5}}}}
    assert average_symmetric_probs(result, result, {"ema_20": ema20, "ema_50": 100.0})[:3] == (
        expected,
        0.5,
        0.5,
    )
    assert reverse_direction_questions({"metadado": "texto"}) == {"metadado": "texto"}


def _sample_candles() -> list[Candle]:
    return [
        Candle(
            "R_10",
            100.0 + i,
            101.0 + i,
            99.0 + i,
            100.5 + i,
            datetime.fromtimestamp(1_764_000_000 + i * 300, tz=UTC),
            1_764_000_000 + i * 300,
        )
        for i in range(5)
    ]


def test_sanitize_settings_removes_sensitive_keys():
    cleaned = sanitize_settings_context(
        {
            "anchor": "R_10",
            "deriv_app_id": "secret123",
            "nested": {"pat_token": "abc", "symbols": ["R_10"], "dsn": "pg://secret"},
        }
    )
    assert cleaned["anchor"] == "R_10"
    assert "deriv_app_id" not in cleaned
    assert cleaned["nested"] == {"symbols": ["R_10"]}

    compact = _compact_trading_settings(
        {
            "anchor": "R_10",
            "infra": {"redis": {"url": "redis://localhost"}},
            "api_config": {"rest_base_url": "https://api.derivws.com"},
            "logging": {"level": "INFO"},
            "telemetry": {"port": 9100},
            "orchestrator": {"cycle_interval_seconds": 300},
            "data_handler": {"history_bars": 120},
            "risk_management": {"params": {"min_stake_pct": 0.01}},
        }
    )
    assert compact == {"duration_m": 5, "signal_period_seconds": 300}


def test_build_technical_narrative_covers_all_regimes():
    candles = _sample_candles()
    bull = build_technical_narrative(
        "R_10",
        {
            "close": 105.0,
            "ema_5": 104.5,
            "ema_9": 104.0,
            "ema_20": 102.0,
            "ema_50": 100.0,
            "ema_spread_atr": 1.0,
            "ema9_slope": 0.25,
            "ema20_slope": 0.2,
            "adx_14": 26.0,
            "di_diff_14": 5.0,
            "hurst_14": 0.65,
            "efficiency_ratio": 0.42,
            "ema20_dist_atr": 1.5,
            "clv": 0.75,
            "macd_hist": 0.5,
            "macd_hist_delta": 0.1,
            "rsi_7": 72.0,
            "rsi_14": 70.0,
            "stoch_k": 85.0,
            "cci_14": 120.0,
            "bollinger_pct_b": 0.9,
            "keltner_pct_b": 1.15,
            "atr_14": 2.0,
            "streak": 3.0,
            "body_atr": 0.5,
        },
        candles,
    )
    assert (
        "bullish immediate flow, close near high with small upper wick" in bull
        and "high readings" in bull
        and "near upper band" in bull
        and "bullish background" in bull
        and "upper extension" in bull
        and "latest completed close=105.00" in bull
        and "Close-to-close changes (oldest first): [+1.000, +1.000, +1.000]" in bull
        and "CALL" not in bull
        and "PUT" not in bull
    )
    bear = build_technical_narrative(
        "R_10",
        {
            "close": 95.0,
            "ema_5": 96.0,
            "ema_9": 97.0,
            "ema_20": 98.0,
            "ema_50": 100.0,
            "ema_spread_atr": -1.0,
            "ema9_slope": -0.25,
            "ema20_slope": -0.2,
            "adx_14": 21.0,
            "di_diff_14": -4.0,
            "hurst_14": 0.40,
            "clv": -0.75,
            "macd_hist": -0.5,
            "macd_hist_delta": -0.1,
            "rsi_7": 25.0,
            "rsi_14": 30.0,
            "bollinger_pct_b": 0.1,
            "keltner_pct_b": -0.15,
            "atr_ratio": 1.20,
            "body_atr": 0.90,
            "streak": -3.0,
        },
        candles,
    )
    assert (
        "bearish immediate flow, close near low with small lower wick" in bear
        and "low readings" in bear
        and "near lower band" in bear
        and "expanding" in bear
        and "bearish background" in bear
        and "lower extension" in bear
        and "large body in low-Hurst range" in bear
    )
    neutral = build_technical_narrative(
        "R_10",
        {
            "close": 101.0,
            "ema_5": 100.0,
            "ema_9": 100.0,
            "ema_20": 98.0,
            "ema_50": 97.0,
            "ema9_slope": -0.1,
            "ema20_slope": -0.1,
            "macd_hist": 0.2,
            "macd_hist_delta": -0.1,
            "atr_ratio": 0.80,
        },
        candles,
    )
    assert (
        "transitional immediate flow, neutral mid-range bar" in neutral
        and "bullish fading" in neutral
        and "neutral" in neutral
        and "mid-band" in neutral
        and "compressed" in neutral
        and "flat background" in neutral
        and "inside extension thresholds" in neutral
    )
    over_up = build_technical_narrative("R_10", {"bollinger_pct_b": 1.02, "hurst_14": 0.60, "squeeze": 1.0}, candles)
    assert "overextended above upper band" in over_up and "high readings" in over_up and "squeeze=on" in over_up
    over_dn = build_technical_narrative(
        "R_10",
        {
            "bollinger_pct_b": -0.02,
            "ema20_slope": 0.0,
            "di_diff_14": 0.0,
            "hurst_14": 0.50,
            "macd_hist": -0.2,
            "macd_hist_delta": 0.1,
        },
        candles,
    )
    assert "overextended below lower band" in over_dn and "low readings" in over_dn and "bearish fading" in over_dn
    for percent_b, side in ((0.98, "upper"), (0.02, "lower"), (1.0, "upper"), (0.0, "lower")):
        position = build_technical_narrative("R_10", {"bollinger_pct_b": percent_b}, candles)
        assert f"near {side} band" in position and "overextended" not in position
    cautions = build_technical_narrative(
        "R_10",
        {"close": 99.0, "upper_wick_atr": 0.50, "clv": 0.0},
        candles,
    )
    assert "upper-wick rejection" in cautions
    cautions_bear = build_technical_narrative(
        "R_10",
        {"close": 101.0, "lower_wick_atr": 0.50, "clv": 0.0},
        candles,
    )
    assert "lower-wick rejection" in cautions_bear


def test_extract_choice_probs_handles_real_schema_and_ties():
    real_payload = {
        "answers": {
            "direction": {
                "choice": "CALL",
                "probabilities": {"CALL": 0.76, "PUT": 0.24},
                "answer_confidence": 0.76,
            }
        }
    }
    direction, p_c, p_p, conf = _extract_choice_probs(real_payload, {"ema_20": 10.0, "ema_50": 9.0})
    assert direction is TradeDirection.CALL
    assert p_c == pytest.approx(0.76)
    assert p_p == pytest.approx(0.24)
    assert conf == pytest.approx(0.76)

    tie_payload = {"probabilities": {"direction": {"CALL": 0.5, "PUT": 0.5}}}
    direction, p_call, p_put, _ = _extract_choice_probs(tie_payload, {"ema_20": 8.0, "ema_50": 9.0})
    assert (direction, p_call, p_put) == (TradeDirection.PUT, 0.5, 0.5)
    with pytest.raises(ValueError, match="LAYA_RESPONSE"):
        _extract_choice_probs({"probabilities": {"direction": {"CALL": math.nan, "PUT": -1.0}}}, {})
    with pytest.raises(ValueError, match="LAYA_RESPONSE"):
        _extract_choice_probs({"probabilities": {"direction": "invalid"}}, {})


@pytest.mark.asyncio
async def test_laya_decision_adapter_decide_async(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="AETH")

    class _FakeAgent:
        def __init__(self):
            self.last_state = None

        def system_one(self, state, questions, **kwargs):
            self.last_state = (json.loads(state), questions)
            return {
                "usage": {"truncated": False, "state_tokens": 100, "state_tokens_dropped": 0},
                "answers": {
                    "direction": {
                        "choice": "PUT",
                        "probabilities": {"CALL": 0.30, "PUT": 0.70},
                        "answer_confidence": 0.70,
                    }
                },
            }

    fake = _FakeAgent()
    monkeypatch.setattr(
        "src.infrastructure.inference.laya_decision_adapter.encode_laya_context",
        lambda agent, state, questions: (json.dumps(state), 512, "test"),
    )
    caplog.set_level(logging.DEBUG, logger="AETH")
    adapter = LayaDecisionAdapter(agent=fake)
    dec = await adapter.decide(
        "R_10",
        _sample_candles(),
        {"ema_20": 100.0, "ema_50": 101.0},
        {"anchor": "R_10", "api_key": "x", "data_handler": {"micro_granularity": 60}},
    )
    assert f"LAYA_CONTEXT | sig=test rubric={LAYA_RUBRIC_VERSION}" in caplog.text
    assert "LAYA_CONTEXT | tokens=100 dropped=0" in caplog.text
    assert dec.direction is TradeDirection.PUT
    assert dec.probability == pytest.approx(0.70)
    assert "duration_m" in fake.last_state[0]["settings"]
    assert "mode" not in fake.last_state[0]["settings"]
    assert len(fake.last_state[0]["recent_candles"]) == 5
    assert fake.last_state[0]["recent_candles"][-1]["t"] == "t0"
    assert "u" in fake.last_state[0]["recent_candles"][-1] and "l" in fake.last_state[0]["recent_candles"][-1]

    # Inferencia simetrica neutraliza vies posicional e desempata por EMA20 >= EMA50
    class _BiasedAgent:
        def system_one(self, _state, questions, **kwargs):
            first = next(iter(questions["direction"]["criteria"]))
            probs = {"CALL": 0.60, "PUT": 0.40} if first == "CALL" else {"CALL": 0.40, "PUT": 0.60}
            return {
                "usage": {"truncated": False, "state_tokens": 100, "state_tokens_dropped": 0},
                "answers": {"direction": {"probabilities": probs, "answer_confidence": 0.60}},
            }

    monkeypatch.setattr(
        "src.infrastructure.inference.laya_decision_adapter.encode_laya_context",
        lambda _a, state, _q: (json.dumps(state), 512, "sym"),
    )
    sym_adapter = LayaDecisionAdapter(agent=_BiasedAgent())
    sym_dec = await sym_adapter.decide("R_10", _sample_candles(), {"ema_20": 99.0, "ema_50": 101.0}, {})
    assert sym_dec.direction is TradeDirection.PUT
    assert sym_dec.prob_call == pytest.approx(0.5) and sym_dec.prob_put == pytest.approx(0.5)

    # Testa _ensure_agent lazy load via monkeypatch
    called = {}
    monkeypatch.setitem(
        __import__("sys").modules,
        "laya",
        SimpleNamespace(
            load=lambda mid, device=None, vegaml=None: (called.setdefault("args", (mid, device, vegaml)), fake)[1]
        ),
    )
    monkeypatch.setitem(
        __import__("sys").modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    lazy_adapter = LayaDecisionAdapter(model_id="convaiinnovations/laya", device="auto")
    assert lazy_adapter._ensure_agent() is fake
    assert called["args"] == ("convaiinnovations/laya", "cpu", False)
    await lazy_adapter.warmup()
    assert fake.last_state[0]["warmup"] is True

    from src.infrastructure.inference.laya_decision_adapter import reverse_direction_questions

    rev = reverse_direction_questions(
        {
            "q1": {
                "instructions": "will it close higher (CALL) or lower (PUT)?",
                "criteria": {"CALL": "up", "PUT": "down"},
            },
            "q2": "plain",
        }
    )
    assert list(rev["q1"]["criteria"].keys()) == ["PUT", "CALL"]
    assert "lower (PUT) or higher (CALL)" in rev["q1"]["instructions"]
    assert rev["q2"] == "plain"


def test_build_technical_narrative_neutral_macd_mixed_rsi_doji_and_custom_config():
    """Cobre hist=0 (neutral), rsi mixed, candle doji (FLAT) e rotulos dinamicos via config."""
    from datetime import UTC, datetime

    from src.domain.models.market_data import Candle

    doji = Candle("R_10", 100.0, 100.5, 99.5, 100.0, datetime.now(UTC), 1_764_000_000)
    text = build_technical_narrative(
        "R_10",
        {
            "close": 100.0,
            "macd_hist": 0.0,
            "macd_hist_delta": 0.0,
            "rsi_14": 70.0,
            "stoch_k": 10.0,
        },
        [doji],
        config={"laya": {"indicators": {"ema_fast": 8, "adx_fast": 12, "rsi_fast": 6}}},
    )
    assert "(neutral, dHist=+0.00)" in text
    assert "(mixed)" in text
    assert "FLAT(+0.000)" in text
    assert "EMA8=" in text and "ADX12=" in text and "RSI6=" in text


def test_build_technical_narrative_distinguishes_trend_continuation_from_rejection():
    """Garante desambiguacao simetrica entre continuacao ativa e rejeicao na banda."""
    candles = _sample_candles()
    bull_cont = build_technical_narrative(
        "R_10",
        {
            "ema_spread_atr": 0.45,
            "macd_hist": 0.3,
            "macd_hist_delta": 0.1,
            "rsi_7": 70.0,
            "bollinger_pct_b": 0.88,
            "upper_wick_atr": 0.05,
        },
        candles,
    )
    assert "high readings (bullish momentum)" in bull_cont
    assert "near upper band (bullish continuation)" in bull_cont

    bear_cont = build_technical_narrative(
        "R_10",
        {
            "ema_spread_atr": -0.45,
            "macd_hist": -0.3,
            "macd_hist_delta": -0.1,
            "rsi_7": 30.0,
            "bollinger_pct_b": 0.12,
            "lower_wick_atr": 0.05,
        },
        candles,
    )
    assert "low readings (bearish momentum)" in bear_cont
    assert "near lower band (bearish continuation)" in bear_cont

    bear_reject = build_technical_narrative(
        "R_10",
        {
            "ema_spread_atr": -0.45,
            "macd_hist": -0.3,
            "macd_hist_delta": 0.05,
            "rsi_7": 30.0,
            "bollinger_pct_b": 0.12,
            "lower_wick_atr": 0.40,
        },
        candles,
    )
    assert "bearish momentum" not in bear_reject
    assert "bearish continuation" not in bear_reject


def test_contexto_preserva_milesimos_do_indice():
    """Mantém a direção de uma mudança menor que um centavo no contexto."""
    from src.infrastructure.inference.laya_decision_adapter import build_laya_state

    bars = [Candle("R_10", 100.0, 100.002, 99.999, 100.001, datetime.now(UTC), 1764000000)]
    state = build_laya_state("R_10", bars, {"close": 100.001}, {"data_handler": {"micro_granularity": 60}})
    assert state["recent_candles"][0]["d"] == 0.001
    assert "close=100.001" in state["analysis"] and "UP(+0.001)" in state["analysis"]


@pytest.mark.parametrize("lado", ["CALL", "PUT"])
def test_score_booleano_nao_e_score_direcional(lado):
    scores = {"CALL": 0.6, "PUT": 0.4, lado: True}
    with pytest.raises(ValueError, match="score booleano"):
        _extract_choice_probs({"probabilities": {"direction": scores}}, {})
