"""Testes da politica configuravel de SKIP para decisoes do Laya."""

from __future__ import annotations

import pytest

from src.domain.indicators.technical_indicators import IndicatorSnapshot
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.trade import TradeDirection
from src.domain.services.laya_skip_policy import evaluate_laya_skip


def _snapshot(*, candle_dir: float = 1.0, macd_hist_delta: float = 0.1, streak: float = 1.0) -> IndicatorSnapshot:
    return IndicatorSnapshot(
        close=4900.0,
        ema_9=4900.0,
        ema_20=4900.0,
        ema_21=4900.0,
        ema_50=4899.0,
        ema_spread_atr=0.5,
        ema20_slope=0.1,
        ema50_slope=0.1,
        rsi_7=55.0,
        rsi_14=55.0,
        macd=0.5,
        macd_signal=0.3,
        macd_hist=0.2,
        macd_hist_delta=macd_hist_delta,
        adx_14=20.0,
        plus_di_14=22.0,
        minus_di_14=18.0,
        di_diff_14=4.0,
        adx_20=20.0,
        di_diff_20=4.0,
        cci_14=20.0,
        cmo_14=10.0,
        stoch_k=60.0,
        stoch_d=55.0,
        williams_r_14=-40.0,
        roc_14=0.05,
        bollinger_pct_b=0.6,
        bollinger_width=0.01,
        keltner_pct_b=0.6,
        atr_14=2.0,
        atr_50=2.0,
        atr_ratio=1.0,
        hurst_14=0.6,
        body_atr=0.5,
        upper_wick_atr=0.1,
        lower_wick_atr=0.1,
        candle_dir=candle_dir,
        streak=streak,
        session_zscore=0.5,
    )


def _decision(direction: TradeDirection = TradeDirection.CALL, prob: float = 0.52) -> LayaDecision:
    pc = prob if direction == TradeDirection.CALL else 1.0 - prob
    return LayaDecision("R_10", direction, prob, pc, 1.0 - pc, prob, 100.0, {})


def test_skip_policy_disabled_allows_trade():
    verdict = evaluate_laya_skip(
        _decision(prob=0.50), _snapshot(candle_dir=-1.0, macd_hist_delta=-0.2, streak=-5.0), {}
    )
    assert verdict.should_skip is False and verdict.reason == ""


def test_skip_policy_min_probability_blocks():
    cfg = {"laya": {"skip_policy": {"enabled": True, "min_probability": 0.51}}}
    verdict = evaluate_laya_skip(_decision(prob=0.505), _snapshot(), cfg)
    assert verdict.should_skip is True and "50.50%<51.00%" in verdict.reason


def test_skip_policy_min_body_atr_blocks_doji_and_allows_normal_candle():
    from dataclasses import replace

    cfg = {"laya": {"skip_policy": {"enabled": True, "min_body_atr": 0.15}}}
    doji = _snapshot()
    doji_low = replace(doji, body_atr=0.03)
    blocked = evaluate_laya_skip(_decision(prob=0.52), doji_low, cfg)
    assert blocked.should_skip is True and "vela_doji(body=0.03ATR<0.15)" in blocked.reason
    allowed = evaluate_laya_skip(_decision(prob=0.52), doji, cfg)
    assert allowed.should_skip is False


def test_skip_policy_counter_momentum_blocks_call_and_put():
    cfg = {"laya": {"skip_policy": {"enabled": True, "block_counter_momentum": True}}}
    call_verdict = evaluate_laya_skip(
        _decision(TradeDirection.CALL), _snapshot(candle_dir=-1.0, macd_hist_delta=-0.1), cfg
    )
    assert call_verdict.should_skip is True and call_verdict.reason == "contra_momentum_vela_e_macd"
    put_verdict = evaluate_laya_skip(_decision(TradeDirection.PUT), _snapshot(candle_dir=1.0, macd_hist_delta=0.1), cfg)
    assert put_verdict.should_skip is True and put_verdict.reason == "contra_momentum_vela_e_macd"
    put_hist_only = evaluate_laya_skip(
        _decision(TradeDirection.PUT), _snapshot(candle_dir=1.0, macd_hist_delta=0.0), cfg
    )
    assert put_hist_only.should_skip is True and put_hist_only.reason == "contra_momentum_vela_e_macd"


def test_skip_policy_bb_extreme_margin_blocks_chasing():
    from dataclasses import replace

    cfg = {"laya": {"skip_policy": {"enabled": True, "bb_extreme_margin": 0.05}}}
    snap_high = replace(_snapshot(), bollinger_pct_b=0.96)
    assert evaluate_laya_skip(_decision(TradeDirection.CALL), snap_high, cfg).reason == "extremo_banda(BB%B=0.96)"
    snap_low = replace(_snapshot(), bollinger_pct_b=0.01)
    assert evaluate_laya_skip(_decision(TradeDirection.PUT), snap_low, cfg).reason == "extremo_banda(BB%B=0.01)"
    snap_mid = replace(_snapshot(), bollinger_pct_b=0.50)
    assert evaluate_laya_skip(_decision(TradeDirection.CALL), snap_mid, cfg).should_skip is False


@pytest.mark.parametrize(
    ("direction", "bollinger_pct_b", "candle_dir", "reason"),
    [
        (TradeDirection.PUT, 0.07, 1.0, "extremo_banda(BB%B=0.07)"),
        (TradeDirection.PUT, 0.00, -1.0, ""),
        (TradeDirection.PUT, -0.01, -1.0, ""),
        (TradeDirection.CALL, 0.93, -1.0, "extremo_banda(BB%B=0.93)"),
        (TradeDirection.CALL, 0.93, 1.0, ""),
        (TradeDirection.PUT, 0.07, 0.0, ""),
        (TradeDirection.CALL, 0.93, 0.0, ""),
        (TradeDirection.PUT, 0.11, 1.0, ""),
    ],
)
def test_skip_policy_bb_extreme_requires_counter_candle(direction, bollinger_pct_b, candle_dir, reason):
    """Veta um extremo de Bollinger somente se a vela fechada contrariar a direção."""
    from dataclasses import replace

    cfg = {
        "laya": {
            "skip_policy": {
                "enabled": True,
                "bb_extreme_margin": 0.10,
                "bb_extreme_requires_counter_candle": True,
            }
        }
    }
    snapshot = replace(_snapshot(candle_dir=candle_dir), bollinger_pct_b=bollinger_pct_b)
    verdict = evaluate_laya_skip(_decision(direction), snapshot, cfg)
    assert verdict.should_skip is bool(reason)
    assert verdict.reason == reason


def test_skip_policy_delay_wick_and_volatility_guards():
    from dataclasses import replace

    cfg = {
        "laya": {
            "skip_policy": {
                "enabled": True,
                "max_entry_delay_seconds": 30,
                "max_counter_wick_atr": 0.75,
                "min_atr_ratio": 0.7,
                "max_atr_ratio": 1.8,
            }
        }
    }
    snap = _snapshot()
    delayed = evaluate_laya_skip(_decision(TradeDirection.CALL), snap, cfg, entry_delay_seconds=45.0)
    assert delayed.should_skip is True and delayed.reason == "atraso_vela(45s>30s)"

    call_wick = replace(snap, upper_wick_atr=0.85, body_atr=0.30)
    assert evaluate_laya_skip(_decision(TradeDirection.CALL), call_wick, cfg).reason == "pavio_rejeicao(0.85ATR>=0.75)"
    put_wick = replace(snap, lower_wick_atr=0.90, body_atr=0.25)
    assert evaluate_laya_skip(_decision(TradeDirection.PUT), put_wick, cfg).reason == "pavio_rejeicao(0.90ATR>=0.75)"

    low_vol = replace(snap, atr_ratio=0.55)
    assert evaluate_laya_skip(_decision(TradeDirection.CALL), low_vol, cfg).reason == "volatilidade_anomala(ratio=0.55)"
    high_vol = replace(snap, atr_ratio=2.10)
    assert evaluate_laya_skip(_decision(TradeDirection.PUT), high_vol, cfg).reason == "volatilidade_anomala(ratio=2.10)"

    ok = evaluate_laya_skip(_decision(TradeDirection.CALL), snap, cfg, entry_delay_seconds=10.0)
    assert ok.should_skip is False


def test_skip_policy_counter_streak_blocks_and_aligned_passes():
    cfg = {
        "laya": {
            "skip_policy": {
                "enabled": True,
                "min_probability": 0.5025,
                "max_counter_streak": 2,
            }
        }
    }
    blocked_call = evaluate_laya_skip(_decision(TradeDirection.CALL), _snapshot(streak=-2.0), cfg)
    assert blocked_call.should_skip is True and blocked_call.reason == "contra_streak(-2)"
    blocked_put = evaluate_laya_skip(
        _decision(TradeDirection.PUT), _snapshot(candle_dir=-1.0, macd_hist_delta=-0.1, streak=3.0), cfg
    )
    assert blocked_put.should_skip is True and blocked_put.reason == "contra_streak(+3)"
    allowed = evaluate_laya_skip(
        _decision(TradeDirection.CALL, prob=0.51), _snapshot(candle_dir=1.0, macd_hist_delta=0.1, streak=1.0), cfg
    )
    assert allowed.should_skip is False and allowed.reason == ""


def test_skip_policy_strong_counter_trend_requires_all_three():
    from dataclasses import replace

    cfg = {"laya": {"skip_policy": {"enabled": True, "block_strong_counter_trend": True}}}
    snap_neg = replace(_snapshot(candle_dir=-1.0, macd_hist_delta=-0.1, streak=-1.0), di_diff_14=-5.0)
    assert (
        evaluate_laya_skip(_decision(TradeDirection.CALL), snap_neg, cfg).reason == "contra_fluxo_triplo(vela+macd+di)"
    )
    snap_pos = replace(_snapshot(candle_dir=1.0, macd_hist_delta=0.1, streak=1.0), di_diff_14=5.0)
    assert (
        evaluate_laya_skip(_decision(TradeDirection.PUT), snap_pos, cfg).reason == "contra_fluxo_triplo(vela+macd+di)"
    )
    snap_two = replace(_snapshot(candle_dir=-1.0, macd_hist_delta=-0.1, streak=-1.0), di_diff_14=5.0)
    assert evaluate_laya_skip(_decision(TradeDirection.CALL), snap_two, cfg).should_skip is False


def test_skip_policy_counter_impulse_and_bb_extreme_wick():
    from dataclasses import replace

    cfg = {
        "laya": {
            "skip_policy": {
                "enabled": True,
                "max_counter_body_atr": 0.8,
                "max_counter_wick_atr": 0.4,
                "counter_wick_bb_margin": 0.1,
            }
        }
    }
    # Pullback pequeno no meio da banda passa mesmo com pavio > 0.40
    c1 = replace(
        _snapshot(candle_dir=-1.0, macd_hist_delta=-0.05, streak=-2.0),
        body_atr=0.24,
        upper_wick_atr=0.51,
        bollinger_pct_b=0.65,
    )
    assert evaluate_laya_skip(_decision(TradeDirection.CALL), c1, cfg).should_skip is False

    # Vela forte contra a direcao com dHist contrario veta
    c8 = replace(
        _snapshot(candle_dir=-1.0, macd_hist_delta=-0.12, streak=-1.0),
        body_atr=1.29,
        upper_wick_atr=0.04,
        bollinger_pct_b=0.53,
    )
    veto_imp = evaluate_laya_skip(_decision(TradeDirection.CALL), c8, cfg)
    assert veto_imp.should_skip is True and veto_imp.reason == "contra_impulso_forte(body=1.29ATR>=0.80)"

    # Rompimento limpo no extremo passa
    c6 = replace(
        _snapshot(candle_dir=1.0, macd_hist_delta=0.20, streak=2.0),
        body_atr=1.48,
        upper_wick_atr=0.05,
        bollinger_pct_b=1.02,
    )
    assert evaluate_laya_skip(_decision(TradeDirection.CALL), c6, cfg).should_skip is False

    # Pavio de rejeicao dominante no extremo de Bollinger veta (CALL e PUT)
    c7 = replace(
        _snapshot(candle_dir=1.0, macd_hist_delta=0.16, streak=3.0),
        body_atr=0.31,
        upper_wick_atr=0.45,
        bollinger_pct_b=1.02,
    )
    veto_wick_call = evaluate_laya_skip(_decision(TradeDirection.CALL), c7, cfg)
    assert veto_wick_call.should_skip is True and veto_wick_call.reason == "pavio_rejeicao(0.45ATR>=0.40)"

    put_extreme = replace(
        _snapshot(candle_dir=-1.0, macd_hist_delta=-0.10, streak=-2.0),
        body_atr=0.25,
        lower_wick_atr=0.48,
        bollinger_pct_b=0.05,
    )
    veto_wick_put = evaluate_laya_skip(_decision(TradeDirection.PUT), put_extreme, cfg)
    assert veto_wick_put.should_skip is True and veto_wick_put.reason == "pavio_rejeicao(0.48ATR>=0.40)"

    z_cfg = {"laya": {"skip_policy": {"enabled": True, "max_abs_zscore": 2.5}}}
    z_snap = replace(_snapshot(), session_zscore=2.73)
    veto_z = evaluate_laya_skip(_decision(TradeDirection.CALL), z_snap, z_cfg)
    assert veto_z.should_skip is True and veto_z.reason == "zscore_extremo(|Z|=2.73>2.50)"
    assert evaluate_laya_skip(_decision(TradeDirection.CALL), _snapshot(), z_cfg).should_skip is False


def test_settings_skip_policy_blocks_c4_wick_and_c5_counter_momentum():
    from dataclasses import replace

    from src.shared.settings_io import load_settings_json

    cfg = load_settings_json()
    assert cfg["laya"]["skip_policy"]["enabled"] is False
    assert cfg["laya"]["skip_policy"]["min_probability"] == 0.0
    strict_cfg = {
        "laya": {
            "skip_policy": {
                **cfg["laya"]["skip_policy"],
                "enabled": True,
                "min_probability": 0.52,
                "max_probability": 0.695,
                "max_counter_body_atr": 0.55,
                "max_counter_wick_atr": 0.4,
                "counter_wick_bb_margin": 0.25,
                "max_keltner_pct_b": 1.12,
                "low_hurst_threshold": 0.5,
                "max_low_hurst_body_atr": 0.8,
                "max_macro_opposed_streak": 3,
            }
        }
    }
    c4_snap = replace(
        _snapshot(candle_dir=1.0, macd_hist_delta=-0.06, streak=1.0),
        body_atr=0.23,
        upper_wick_atr=0.58,
        lower_wick_atr=0.0,
        bollinger_pct_b=0.81,
    )
    v4 = evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.65), c4_snap, strict_cfg)
    assert v4.should_skip is True and "pavio_rejeicao" in v4.reason

    c5_snap = replace(
        _snapshot(candle_dir=-1.0, macd_hist_delta=-0.17, streak=-1.0),
        body_atr=0.67,
        upper_wick_atr=0.05,
        lower_wick_atr=0.10,
        bollinger_pct_b=0.62,
    )
    v5 = evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.65), c5_snap, strict_cfg)
    assert v5.should_skip is True and "contra_impulso_forte" in v5.reason

    c3_climax = evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.7673), _snapshot(streak=4.0), strict_cfg)
    assert c3_climax.should_skip is True and "climax_probabilidade" in c3_climax.reason
    c3_trend = evaluate_laya_skip(
        _decision(TradeDirection.PUT, prob=0.5924),
        replace(_snapshot(candle_dir=-1.0, macd_hist_delta=-0.01, streak=-2.0), efficiency_ratio=0.35),
        cfg,
    )
    assert c3_trend.should_skip is False

    assert cfg["laya"]["skip_policy"]["enabled"] is False
    c16_cfg = {
        "laya": {
            "skip_policy": {"enabled": True, "bb_extreme_margin": 0.08, "bb_extreme_requires_counter_candle": True}
        }
    }
    c16_snap = replace(_snapshot(candle_dir=-1.0, macd_hist_delta=0.14, streak=-1.0), bollinger_pct_b=0.92)
    assert "extremo_banda" in evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.65), c16_snap, c16_cfg).reason

    streak_cfg = {"laya": {"skip_policy": {"enabled": True, "max_same_streak": 3}}}
    assert (
        "exaustao_streak"
        in evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.65), _snapshot(streak=3.0), streak_cfg).reason
    )

    ratio_cfg = {"laya": {"skip_policy": {"enabled": True, "max_atr_ratio": 1.2}}}
    assert (
        "volatilidade_anomala"
        in evaluate_laya_skip(
            _decision(TradeDirection.CALL, prob=0.65), replace(_snapshot(), atr_ratio=1.5), ratio_cfg
        ).reason
    )

    kc_cfg = {"laya": {"skip_policy": {"enabled": True, "max_keltner_pct_b": 1.1}}}
    assert (
        "exaustao_keltner"
        in evaluate_laya_skip(
            _decision(TradeDirection.CALL, prob=0.65), replace(_snapshot(), keltner_pct_b=1.2), kc_cfg
        ).reason
    )

    hurst_cfg = {"laya": {"skip_policy": {"enabled": True, "low_hurst_threshold": 0.5, "max_low_hurst_body_atr": 0.8}}}
    assert (
        "impulso_esticado_range"
        in evaluate_laya_skip(
            _decision(TradeDirection.CALL, prob=0.65),
            replace(_snapshot(candle_dir=1.0), hurst_14=0.4, body_atr=0.9),
            hurst_cfg,
        ).reason
    )

    macro_cfg = {
        "laya": {"skip_policy": {"enabled": True, "max_macro_opposed_streak": 3, "macro_opposed_spread_atr": 0.5}}
    }
    assert (
        "exaustao_pullback_macro"
        in evaluate_laya_skip(
            _decision(TradeDirection.CALL, prob=0.65), replace(_snapshot(streak=3.0), ema_spread_atr=-0.6), macro_cfg
        ).reason
    )
    c8_trend = replace(
        _snapshot(candle_dir=-1.0, macd_hist_delta=-0.10, streak=-1.0), bollinger_pct_b=0.09, efficiency_ratio=0.35
    )
    assert evaluate_laya_skip(_decision(TradeDirection.PUT, prob=0.6482), c8_trend, cfg).should_skip is False

    c17_snap = replace(
        _snapshot(candle_dir=-1.0, macd_hist_delta=0.01, streak=-2.0),
        bollinger_pct_b=0.76,
        stoch_k=76.54,
        stoch_d=88.98,
    )
    cm_cfg = {"laya": {"skip_policy": {"enabled": True, "block_counter_momentum": True}}}
    v17 = evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.65), c17_snap, cm_cfg)
    assert v17.should_skip is True and v17.reason == "contra_momentum_vela_e_macd"

    kc_snap = replace(_snapshot(), keltner_pct_b=1.18)
    assert (
        "exaustao_keltner" in evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.62), kc_snap, strict_cfg).reason
    )
    kc_put = replace(_snapshot(candle_dir=-1.0), keltner_pct_b=-0.15)
    assert "exaustao_keltner" in evaluate_laya_skip(_decision(TradeDirection.PUT, prob=0.62), kc_put, strict_cfg).reason
    lh_snap = replace(_snapshot(candle_dir=1.0), hurst_14=0.49, body_atr=0.96)
    assert (
        "impulso_esticado_range"
        in evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.60), lh_snap, strict_cfg).reason
    )
    macro_cfg = {
        "laya": {"skip_policy": {"enabled": True, "max_macro_opposed_streak": 3, "macro_opposed_spread_atr": 0.5}}
    }
    macro_snap = replace(_snapshot(candle_dir=1.0, streak=-4.0), ema_spread_atr=1.09)
    assert (
        "exaustao_pullback_macro"
        in evaluate_laya_skip(_decision(TradeDirection.PUT, prob=0.60), macro_snap, macro_cfg).reason
    )

    streak_cfg = {"laya": {"skip_policy": {"enabled": True, "max_counter_streak": 2, "max_same_streak": 4}}}
    assert (
        evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.65), c17_snap, streak_cfg).reason
        == "contra_streak(-2)"
    )
    assert (
        evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.65), _snapshot(streak=4.0), streak_cfg).reason
        == "exaustao_streak(+4)"
    )


def test_skip_policy_lateral_regime_and_strong_directional_counter_trend():
    from dataclasses import replace

    from src.shared.settings_io import load_settings_json

    base_cfg = load_settings_json()
    cfg = {
        "laya": {
            "skip_policy": {
                **base_cfg["laya"]["skip_policy"],
                "enabled": True,
                "min_probability": 0.54,
                "trend_min_probability": 0.53,
                "trend_min_er": 0.3,
                "max_abs_zscore": 2.5,
                "bb_extreme_margin": 0.08,
                "bb_extreme_requires_counter_candle": False,
                "lateral_max_adx_slow": 19.5,
                "lateral_max_er": 0.25,
                "min_efficiency_ratio": 0.22,
                "counter_trend_min_adx": 25.0,
                "counter_trend_min_di_diff": 10.0,
                "counter_trend_min_er": 0.5,
            }
        }
    }
    lateral_snap = replace(_snapshot(), adx_20=18.22, efficiency_ratio=0.20)
    v_lat = evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.58), lateral_snap, cfg)
    assert v_lat.should_skip is True and "regime_lateral" in v_lat.reason

    # Apenas um dos criterios abaixo do limiar nao aciona regime_lateral quando min_efficiency_ratio=0
    cfg_lat_only = {"laya": {"skip_policy": {**cfg["laya"]["skip_policy"], "min_efficiency_ratio": 0.0}}}
    not_lat_adx = replace(_snapshot(), adx_20=20.5, efficiency_ratio=0.10)
    assert evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.58), not_lat_adx, cfg_lat_only).should_skip is False
    not_lat_er = replace(_snapshot(), adx_20=18.0, efficiency_ratio=0.30)
    assert evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.58), not_lat_er, cfg).should_skip is False

    # Bloqueio de ruido por ER10 < 0.22 e liberacao de sinal limpo em 54.0%
    noise_snap = replace(_snapshot(), adx_20=25.0, efficiency_ratio=0.20)
    v_noise = evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.54), noise_snap, cfg)
    assert v_noise.should_skip is True and "ruido_er_baixo" in v_noise.reason
    clean_snap = replace(_snapshot(), adx_20=25.0, efficiency_ratio=0.35)
    assert evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.54), clean_snap, cfg).should_skip is False

    # Corte dinamico por regime: 53.0% com confluencia de tendencia (ER10>=0.30 + EMA9/EMA20 + dDI) vs 54.0% neutro
    trend_call = replace(_snapshot(), ema_9=4902.0, ema_20=4900.0, di_diff_14=6.0, efficiency_ratio=0.35)
    assert evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.532), trend_call, cfg).should_skip is False
    v_low_trend = evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.525), trend_call, cfg)
    assert v_low_trend.should_skip is True and "52.50%<53.00%" in v_low_trend.reason

    trend_put = replace(_snapshot(), ema_9=4898.0, ema_20=4900.0, di_diff_14=-6.0, efficiency_ratio=0.35)
    assert evaluate_laya_skip(_decision(TradeDirection.PUT, prob=0.532), trend_put, cfg).should_skip is False
    neutral_put = replace(_snapshot(), ema_9=4901.0, ema_20=4900.0, di_diff_14=-6.0, efficiency_ratio=0.35)
    v_neutral = evaluate_laya_skip(_decision(TradeDirection.PUT, prob=0.532), neutral_put, cfg)
    assert v_neutral.should_skip is True and "53.20%<54.00%" in v_neutral.reason

    # Guardrails anti-exaustao bloqueiam entradas em fundo/topo extremo (ex.: c4/c5/c7/c10)
    z_snap = replace(_snapshot(), session_zscore=-2.56, efficiency_ratio=0.61)
    assert "zscore_extremo" in evaluate_laya_skip(_decision(TradeDirection.PUT, prob=0.55), z_snap, cfg).reason
    bb_snap = replace(_snapshot(), bollinger_pct_b=0.02, efficiency_ratio=0.42)
    assert "extremo_banda" in evaluate_laya_skip(_decision(TradeDirection.PUT, prob=0.55), bb_snap, cfg).reason

    # Contra-tendencia forte: CALL com ADX10>25, dDI<-10 e ER10>0.50 (ex.: c9/c10/c11)
    ct_call_snap = replace(_snapshot(), adx_14=30.13, di_diff_14=-16.12, efficiency_ratio=0.57)
    v_ct_call = evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.58), ct_call_snap, cfg)
    assert v_ct_call.should_skip is True and "contra_tendencia_forte" in v_ct_call.reason
    # PUT a favor da mesma tendencia passa
    assert evaluate_laya_skip(_decision(TradeDirection.PUT, prob=0.58), ct_call_snap, cfg).should_skip is False

    # Inverso para PUT: ADX10>25, dDI>10 e ER10>0.50
    ct_put_snap = replace(_snapshot(), adx_14=28.0, di_diff_14=12.5, efficiency_ratio=0.60)
    v_ct_put = evaluate_laya_skip(_decision(TradeDirection.PUT, prob=0.58), ct_put_snap, cfg)
    assert v_ct_put.should_skip is True and "contra_tendencia_forte" in v_ct_put.reason
    assert evaluate_laya_skip(_decision(TradeDirection.CALL, prob=0.58), ct_put_snap, cfg).should_skip is False
