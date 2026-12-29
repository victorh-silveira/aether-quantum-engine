"""Testes unitarios da camada de dominio linear (modelos e politica LogL2)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from src.domain.decision.linear_gates import LinearGateConfig, evaluate_linear_gates
from src.domain.decision.linear_logl2_policy import (
    LinearLogL2Model,
    extract_linear_m15_features,
)
from src.domain.models.linear_order import (
    LinearSide,
    compute_linear_pnl,
    compute_recovery_profit_target,
    compute_target_volume_lots,
)
from src.domain.models.market_data import Candle


def _make_candles(count: int = 55, *, base: float = 150.0, step: float = 0.05) -> list[Candle]:
    candles: list[Candle] = []
    price = base
    for i in range(count):
        nxt = price + (step if i % 3 != 0 else -step * 0.5)
        candles.append(
            Candle(
                "frxUSDJPY",
                price,
                max(price, nxt) + 0.02,
                min(price, nxt) - 0.02,
                nxt,
                datetime.fromtimestamp(1798400000 + i * 900, tz=UTC),
                1798400000 + i * 900,
            )
        )
        price = nxt
    return candles


def test_compute_linear_pnl_long_short_e_erros():
    """Calcula retorno bruto/liquido e valida entradas invalidas."""
    gross_l, net_l, pnl_l = compute_linear_pnl(LinearSide.LONG, 150.0, 150.15, 10000.0, 0.5)
    assert gross_l == pytest.approx(10.0)
    assert net_l == pytest.approx(9.5)
    assert pnl_l == pytest.approx(9.5)

    gross_s, net_s, pnl_s = compute_linear_pnl(LinearSide.SHORT, 150.0, 149.85, 10000.0, 1.0)
    assert gross_s == pytest.approx(10.0)
    assert net_s == pytest.approx(9.0)
    assert pnl_s == pytest.approx(9.0)

    with pytest.raises(ValueError, match="Parametros invalidos"):
        compute_linear_pnl(LinearSide.LONG, 0.0, 150.0, 10000.0, 0.5)
    with pytest.raises(ValueError, match="Parametros invalidos"):
        compute_linear_pnl(LinearSide.LONG, 150.0, 150.0, 10000.0, -0.1)


def test_extract_linear_m15_features_e_validacoes():
    """Extrai 18 atributos causais ou retorna None para historico curto/invalido."""
    assert extract_linear_m15_features(_make_candles(20)) is None
    bad = _make_candles(50)
    bad[10] = Candle("frxUSDJPY", 150.0, 150.0, 0.0, 0.0, datetime.fromtimestamp(bad[10].epoch, tz=UTC), bad[10].epoch)
    assert extract_linear_m15_features(bad) is None

    fv = extract_linear_m15_features(_make_candles(55))
    assert fv is not None and len(fv) == 18
    assert all(math.isfinite(x) for x in fv)


def test_linear_logl2_model_inferencia_decisao_e_sha256():
    """Valida predicao, gates de spread/margem/historico e integridade SHA-256."""
    weights = (0.5,) + (0.0,) * 17
    scale = (0.0,) + (1.0,) * 17
    model = LinearLogL2Model(
        symbol="frxUSDJPY",
        granularity_seconds=900,
        mean=(0.0,) * 18,
        scale=scale,
        weights=weights,
        bias=1.0,
        margin_threshold=0.04,
        model_version="linear-test-v1",
    )
    with pytest.raises(ValueError, match="Dimensao"):
        model.predict_proba_up((0.1, 0.2))

    assert model.predict_proba_up((1.0,) + (0.0,) * 17) > 0.6

    candles = _make_candles(55)
    assert model.decide(candles, spread_bps=2.0, max_spread_bps=1.5).reason == "spread_acima_limite"
    assert model.decide(candles[:10], spread_bps=0.5).reason == "historico_insuficiente"

    sig_long = model.decide(candles, spread_bps=0.5)
    assert sig_long.side is LinearSide.LONG and sig_long.reason == "ok"

    model_short = LinearLogL2Model(
        symbol="frxUSDJPY",
        granularity_seconds=900,
        mean=(0.0,) * 18,
        scale=(1.0,) * 18,
        weights=(0.0,) * 18,
        bias=-1.0,
        margin_threshold=0.04,
        model_version="linear-test-v1",
    )
    sig_short = model_short.decide(candles, spread_bps=0.5)
    assert sig_short.side is LinearSide.SHORT and sig_short.reason == "ok"

    model_flat = LinearLogL2Model(
        symbol="frxUSDJPY",
        granularity_seconds=900,
        mean=(0.0,) * 18,
        scale=(1.0,) * 18,
        weights=(0.0,) * 18,
        bias=0.05,
        margin_threshold=0.04,
        model_version="linear-test-v1",
    )
    assert model_flat.decide(candles, spread_bps=0.5).reason == "margem_insuficiente"

    payload = model.to_dict()
    reloaded = LinearLogL2Model.from_dict(payload)
    assert reloaded == model
    payload["bias"] = 9.9
    with pytest.raises(ValueError, match="SHA-256"):
        LinearLogL2Model.from_dict(payload)


def test_compute_target_volume_lots_meta_diaria_e_limites():
    """Dimensiona melhor lote para meta de 2% respeitando teto de 5% e step."""
    with pytest.raises(ValueError, match="Parametros de risco"):
        compute_target_volume_lots(
            balance=10000.0,
            remaining_profit_target_usd=200.0,
            profit_per_lot_usd=2500.0,
            margin_per_lot_usd=250.0,
            max_risk_pct=0.06,
        )
    assert (
        compute_target_volume_lots(
            balance=10000.0,
            remaining_profit_target_usd=0.0,
            profit_per_lot_usd=2500.0,
            margin_per_lot_usd=250.0,
        )
        == 0.0
    )
    assert (
        compute_target_volume_lots(
            balance=10000.0,
            remaining_profit_target_usd=200.0,
            profit_per_lot_usd=2500.0,
            margin_per_lot_usd=250.0,
            max_risk_pct=0.05,
            volume_min=0.005,
            volume_step=0.001,
            volume_max=2.0,
        )
        == 0.08
    )
    assert (
        compute_target_volume_lots(
            balance=10000.0,
            remaining_profit_target_usd=200.0,
            profit_per_lot_usd=100.0,
            margin_per_lot_usd=250.0,
            max_risk_pct=0.05,
            volume_min=0.01,
            volume_step=0.01,
            volume_max=5.0,
        )
        == 2.0
    )
    assert (
        compute_target_volume_lots(
            balance=10000.0,
            remaining_profit_target_usd=200.0,
            profit_per_lot_usd=1000.0,
            margin_per_lot_usd=0.0,
            max_risk_pct=0.05,
            volume_min=0.01,
            volume_step=0.0,
            volume_max=0.0,
        )
        == 0.2
    )
    assert (
        compute_target_volume_lots(
            balance=1000.0,
            remaining_profit_target_usd=5.0,
            profit_per_lot_usd=1000.0,
            margin_per_lot_usd=100.0,
            max_risk_pct=0.05,
            volume_min=0.01,
            volume_step=0.01,
            volume_max=1.0,
        )
        == 0.01
    )
    assert (
        compute_target_volume_lots(
            balance=100.0,
            remaining_profit_target_usd=5.0,
            profit_per_lot_usd=1000.0,
            margin_per_lot_usd=1000.0,
            max_risk_pct=0.05,
            volume_min=0.01,
            volume_step=0.01,
            volume_max=1.0,
        )
        == 0.0
    )


def test_compute_recovery_profit_target_modos():
    """Valida os modos recovery_capped, loss_plus_win, fixed com fatias e erros."""
    with pytest.raises(ValueError, match="base_profit_pct"):
        compute_recovery_profit_target(
            initial_balance=10000.0,
            remaining_profit_usd=200.0,
            pending_loss_usd=0.0,
            base_profit_pct=0.0,
        )
    assert (
        compute_recovery_profit_target(
            initial_balance=10000.0,
            remaining_profit_usd=0.0,
            pending_loss_usd=50.0,
        )
        == 0.0
    )
    assert (
        compute_recovery_profit_target(
            initial_balance=10000.0,
            remaining_profit_usd=200.0,
            pending_loss_usd=0.0,
            base_profit_pct=0.005,
            recovery_mode="recovery_capped",
        )
        == 50.0
    )
    assert (
        compute_recovery_profit_target(
            initial_balance=10000.0,
            remaining_profit_usd=250.0,
            pending_loss_usd=100.0,
            base_profit_pct=0.005,
            recovery_mode="recovery_capped",
        )
        == 100.0
    )
    assert (
        compute_recovery_profit_target(
            initial_balance=10000.0,
            remaining_profit_usd=250.0,
            pending_loss_usd=100.0,
            base_profit_pct=0.005,
            recovery_mode="loss_plus_win",
        )
        == 150.0
    )
    assert (
        compute_recovery_profit_target(
            initial_balance=10000.0,
            remaining_profit_usd=250.0,
            pending_loss_usd=100.0,
            base_profit_pct=0.005,
            recovery_mode="fixed",
        )
        == 50.0
    )
    with pytest.raises(ValueError, match="desconhecido"):
        compute_recovery_profit_target(
            initial_balance=10000.0,
            remaining_profit_usd=200.0,
            pending_loss_usd=0.0,
            recovery_mode="invalido",
        )


def test_evaluate_linear_gates_todos_filtros():
    """Valida todos os gates operacionais e SKIPs do motor MT5."""
    cfg = LinearGateConfig(enabled=True)
    ind = {"adx_14": 18.0, "atr_ratio": 1.1, "hurst_14": 0.50}
    assert (
        evaluate_linear_gates(
            config=LinearGateConfig(),
            spread_bps=9.9,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.SHORT,
            ensemble_prob_up=0.50,
            indicators={},
        ).reason
        == "gates_desativados"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=2.0,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.60,
            indicators=ind,
        ).reason
        == "spread_acima_limite"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.60,
            indicators=ind,
            entry_drift_atr=0.80,
        ).reason
        == "preco_deslocado"
    )
    assert (
        evaluate_linear_gates(
            config=LinearGateConfig(enabled=True, max_entry_drift_atr=0.0),
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.60,
            indicators=ind,
            entry_drift_atr=1.20,
        ).reason
        == "ok"
    )
    cfg_cons = LinearGateConfig(enabled=True, require_consensus=True, conflict_margin=0.03)
    assert (
        evaluate_linear_gates(
            config=LinearGateConfig(enabled=True, require_consensus=False),
            spread_bps=0.7,
            laya_side=LinearSide.SHORT,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.518,
            indicators=ind,
            laya_prob_call=0.43,
            logl2_prob_up=0.54,
        ).reason
        == "ok"
    )
    assert (
        evaluate_linear_gates(
            config=cfg_cons,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.SHORT,
            ensemble_prob_up=0.493,
            indicators=ind,
            laya_prob_call=0.54,
            logl2_prob_up=0.485,
        ).reason
        == "ok"
    )
    assert (
        evaluate_linear_gates(
            config=cfg_cons,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.SHORT,
            ensemble_prob_up=0.47,
            indicators=ind,
            laya_prob_call=0.55,
            logl2_prob_up=0.45,
        ).reason
        == "conflito_forte_laya_logl2"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.SHORT,
            ensemble_prob_up=0.60,
            indicators=ind,
        ).reason
        == "conflito_forte_laya_logl2"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.502,
            indicators=ind,
        ).reason
        == "margem_insuficiente"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.55,
            indicators={"adx_14": 8.0, "atr_ratio": 1.0, "hurst_14": 0.5},
        ).reason
        == "adx_lateral"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.55,
            indicators={"adx_14": 18.0, "atr_ratio": 3.0, "hurst_14": 0.5},
        ).reason
        == "volatilidade_extrema"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.55,
            indicators={"adx_14": 18.0, "atr_ratio": 1.0, "hurst_14": 0.30},
        ).reason
        == "hurst_ruidoso"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.SHORT,
            logl2_side=LinearSide.SHORT,
            ensemble_prob_up=0.47,
            indicators={"adx_14": 48.0, "atr_ratio": 1.0, "hurst_14": 0.45, "rsi_7": 30.0, "bollinger_pct_b": 0.20},
        ).reason
        == "exaustao_tendencia"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.54,
            indicators={"adx_14": 48.0, "atr_ratio": 1.0, "hurst_14": 0.45, "rsi_7": 70.0, "bollinger_pct_b": 0.80},
        ).reason
        == "exaustao_tendencia"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.54,
            indicators={"adx_14": 48.0, "atr_ratio": 1.0, "hurst_14": 0.45, "rsi_7": 55.0, "bollinger_pct_b": 0.55},
        ).reason
        == "ok"
    )
    assert (
        evaluate_linear_gates(
            config=LinearGateConfig(enabled=True, exhaustion_adx=0.0),
            spread_bps=0.7,
            laya_side=LinearSide.SHORT,
            logl2_side=LinearSide.SHORT,
            ensemble_prob_up=0.47,
            indicators={"adx_14": 48.0, "atr_ratio": 1.0, "hurst_14": 0.45, "rsi_7": 30.0, "bollinger_pct_b": 0.20},
        ).reason
        == "ok"
    )
    res_ok = evaluate_linear_gates(
        config=cfg,
        spread_bps=0.7,
        laya_side=LinearSide.LONG,
        logl2_side=LinearSide.LONG,
        ensemble_prob_up=0.55,
        indicators=ind,
    )
    assert res_ok.allowed is True and res_ok.reason == "ok"


def test_evaluate_linear_gates_filtro_tendencia_ema():
    """Garante bloqueio contra tendencia EMA20/50 mesmo com outros gates desligados."""
    cfg = LinearGateConfig(enabled=False, require_ema_trend=True)
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.55,
            indicators={"ema_20": 1.05, "ema_50": 1.08},
        ).reason
        == "contra_tendencia_ema"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.SHORT,
            logl2_side=LinearSide.SHORT,
            ensemble_prob_up=0.45,
            indicators={"ema_20": 1.09, "ema_50": 1.06},
        ).reason
        == "contra_tendencia_ema"
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.55,
            indicators={"ema_20": 1.09, "ema_50": 1.06},
        ).allowed
        is True
    )
    assert (
        evaluate_linear_gates(
            config=cfg,
            spread_bps=0.7,
            laya_side=LinearSide.LONG,
            logl2_side=LinearSide.LONG,
            ensemble_prob_up=0.55,
            indicators={"ema_20": 0.0, "ema_50": 0.0},
        ).allowed
        is True
    )


def test_anti_martingale_e_zscore_20():
    """Valida Paroli 3x em compute_recovery_profit_target e compute_zscore_20."""
    from src.domain.decision.linear_gates import compute_zscore_20

    assert (
        compute_recovery_profit_target(
            initial_balance=100.0,
            remaining_profit_usd=50.0,
            pending_loss_usd=0.0,
            base_profit_pct=0.02,
            recovery_mode="anti_martingale",
            win_streak=0,
        )
        == 2.0
    )
    assert (
        compute_recovery_profit_target(
            initial_balance=100.0,
            remaining_profit_usd=50.0,
            pending_loss_usd=0.0,
            base_profit_pct=0.02,
            recovery_mode="anti_martingale",
            win_streak=2,
        )
        == 4.0
    )
    assert (
        compute_recovery_profit_target(
            initial_balance=100.0,
            remaining_profit_usd=50.0,
            pending_loss_usd=0.0,
            base_profit_pct=0.02,
            recovery_mode="anti_martingale",
            win_streak=6,
        )
        == 6.0
    )

    short_candles = _make_candles(15)
    assert compute_zscore_20(short_candles) == 0.0
    flat_candles = [
        Candle(
            symbol="EURUSD",
            open=1.10,
            high=1.10,
            low=1.10,
            close=1.10,
            time=short_candles[0].time,
            epoch=1700000000 + i * 86400,
        )
        for i in range(25)
    ]
    assert compute_zscore_20(flat_candles) == 0.0
    neg_candles = list(short_candles) + _make_candles(10)
    neg_candles[-1] = Candle(
        symbol="EURUSD",
        open=1.0,
        high=1.0,
        low=0.5,
        close=0.5,
        time=short_candles[0].time,
        epoch=1700009999,
    )
    assert compute_zscore_20(neg_candles) < -2.0
