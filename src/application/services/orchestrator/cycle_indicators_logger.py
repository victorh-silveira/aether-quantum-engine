"""Logger obrigatorio dos indicadores do ciclo, decisao e probabilidades do Laya."""

from __future__ import annotations

from typing import Any

from src.domain.features.feature_vector import FeatureVector
from src.domain.indicators.indicator_config import resolve_indicator_config
from src.domain.indicators.technical_indicators import IndicatorSnapshot
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.laya_execution import laya_cycle_granularity
from src.presentation.terminal.log_context import bind_log_context, get_log_context, restore_log_context


def log_laya_cycle_decision(
    orch: Any,
    snapshot: IndicatorSnapshot | FeatureVector,
    decision: LayaDecision,
) -> None:
    """Emite no logger AETH todos os indicadores, direcao e probabilidades antes da cotacao."""
    cfg = resolve_indicator_config(getattr(orch, "config", None))
    fv = snapshot if isinstance(snapshot, FeatureVector) else FeatureVector.from_legacy_snapshot(snapshot.to_dict())
    tf = f"M{max(1, laya_cycle_granularity(getattr(orch, 'config', None) or {}) // 60)}"
    prev_cid, prev_sym = get_log_context()
    bind_log_context(cycle_id=int(getattr(orch, "_active_cycle_id", 0) or 0), symbol=decision.symbol)
    try:
        orch.logger.info("")
        orch.logger.debug("------------------------------------------------------------------------")
        orch.logger.debug("INDICATORS | %s %s | close=%.2f", decision.symbol, tf, fv.close)
        orch.logger.debug(
            "  TENDENCIA    | EMA%d=%.2f | EMA%d=%.2f | EMA%d=%.2f | EMA%d=%.2f | EMA%d=%.2f",
            cfg.ema_ultra_fast,
            fv.ema_3,
            cfg.ema_fast,
            fv.ema_8,
            cfg.ema_mid,
            fv.ema_15,
            cfg.ema_mid_alt,
            fv.ema_21,
            cfg.ema_slow,
            fv.ema_50,
        )
        orch.logger.debug(
            "  INCLINACAO   | spread=%.2fATR | sl%d=%.2f | sl%d=%.2f | sl%d=%.2f",
            fv.ema_15_50_spread_atr,
            cfg.ema_fast,
            fv.ema_8_slope_atr,
            cfg.ema_mid,
            fv.ema_15_slope_atr,
            cfg.ema_slow,
            fv.ema_50_slope_atr,
        )
        orch.logger.debug(
            "  MOMENTUM     | RSI%d=%.2f | RSI%d=%.2f | MACD=%.2f | sig=%.2f | hist=%+.2f | dHist=%+.2f",
            cfg.rsi_fast,
            fv.rsi_4,
            cfg.rsi_slow,
            fv.rsi_10,
            fv.macd_line,
            fv.macd_signal,
            fv.macd_hist,
            fv.macd_hist_delta,
        )
        orch.logger.debug(
            "  DIRECAO      | ADX%d=%.2f (+DI=%.2f -DI=%.2f dDI=%+.2f)",
            cfg.adx_fast,
            fv.adx_8,
            fv.plus_di_8,
            fv.minus_di_8,
            fv.di_diff_8,
        )
        orch.logger.debug(
            "  DIRECAO      | ADX%d=%.2f (+DI=%.2f -DI=%.2f dDI=%+.2f)",
            cfg.adx_slow,
            fv.adx_12,
            fv.plus_di_12,
            fv.minus_di_12,
            fv.di_diff_12,
        )
        orch.logger.debug(
            "  OSCILADORES  | CCI%d=%.2f | CMO%d=%.2f | Stoch=%.2f/%.2f | WR%d=%.2f",
            cfg.cci_period,
            fv.cci_8,
            cfg.cmo_period,
            fv.cmo_7,
            fv.stoch_k,
            fv.stoch_d,
            cfg.williams_r_period,
            fv.williams_r_6,
        )
        orch.logger.debug(
            "  VARIACAO     | ROC%d=%.2f | ROC%d=%.2f",
            cfg.roc_fast_period,
            fv.roc_2,
            cfg.roc_period,
            fv.roc_7,
        )
        orch.logger.debug(
            "  VOLATILIDADE | BB%%B=%.2f | BBw=%.2f%% | KC%%B=%.2f",
            fv.bollinger_pct_b_16,
            fv.bollinger_width_16 * 100.0,
            fv.keltner_pct_b,
        )
        orch.logger.debug(
            "  AMPLITUDE    | ATR%d=%.2f | ATR%d=%.2f | ratio=%.2f | sqz=%.0f",
            cfg.atr_fast,
            fv.atr_8,
            cfg.atr_slow,
            fv.atr_34,
            fv.atr_ratio,
            fv.squeeze,
        )
        orch.logger.debug(
            "  ESTRUTURA    | Hurst%d=%.2f | ER%d=%.2f | Z%d=%.2f | dEMA%d=%+.2fATR",
            cfg.hurst_window,
            fv.hurst_24,
            cfg.er_period,
            fv.efficiency_ratio_8,
            cfg.zscore_window,
            fv.zscore_36,
            cfg.ema_mid,
            fv.distance_ema_15_atr,
        )
        orch.logger.debug(
            "  VELA         | CLV=%+.2f | body=%.2fATR | wick=%.2f/%.2f | dir=%+.2f | streak=%+.2f",
            fv.clv,
            fv.body_atr,
            fv.upper_wick_atr,
            fv.lower_wick_atr,
            fv.candle_dir,
            fv.streak,
        )
        orch.logger.info(
            "LAYA_DECISION | %s %s | dir=%s | score_call=%.2f%% | score_put=%.2f%% | score_lado=%.2f | conf=%.2f | fv=%s",
            decision.symbol,
            tf,
            decision.direction.name,
            decision.prob_call * 100.0,
            decision.prob_put * 100.0,
            decision.probability,
            decision.confidence,
            fv.feature_version,
        )
        orch.logger.debug(
            "  METADATA     | feature_version=%s | feature_hash=%s | rubric_version=%s | rubric_hash=%s",
            fv.feature_version,
            decision.feature_hash or fv.feature_hash(),
            decision.rubric_version,
            decision.rubric_hash,
        )
    finally:
        restore_log_context(prev_cid, prev_sym)


def log_laya_cycle_sizing(orch: Any, decision: LayaDecision, stake: float, stake_pct: float, balance: float) -> None:
    """Registra o dimensionamento assim que a política ou a cotação termina."""
    orch.logger.info(
        "  MODELO       | lat=%.2fms | stake_estimada=$%.2f (%.2f%%) | banca=$%.2f",
        decision.latency_ms,
        stake,
        stake_pct * 100.0,
        balance,
    )
    model, _, revision_fingerprint = getattr(decision, "model_version", "convaiinnovations/laya").partition("@")
    revision, _, fingerprint = revision_fingerprint.partition(":")
    orch.logger.debug("  MODELO       | model=%s", model)
    orch.logger.debug("  MODELO       | revision=%s", revision)
    orch.logger.debug("  MODELO       | fingerprint=%s", fingerprint)
