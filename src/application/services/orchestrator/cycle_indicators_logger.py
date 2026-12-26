"""Logger obrigatorio dos indicadores do ciclo, decisao e probabilidades do Laya."""

from __future__ import annotations

from typing import Any

from src.domain.indicators.indicator_config import resolve_indicator_config
from src.domain.indicators.technical_indicators import IndicatorSnapshot
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.laya_execution import laya_cycle_granularity
from src.presentation.terminal.log_context import bind_log_context, get_log_context, restore_log_context


def log_laya_cycle_decision(
    orch: Any,
    snapshot: IndicatorSnapshot,
    decision: LayaDecision,
) -> None:
    """Emite no logger AETH todos os indicadores, direcao e probabilidades antes da cotacao."""
    cfg = resolve_indicator_config(getattr(orch, "config", None))
    tf = f"M{max(1, laya_cycle_granularity(getattr(orch, 'config', None) or {}) // 60)}"
    prev_cid, prev_sym = get_log_context()
    bind_log_context(cycle_id=int(getattr(orch, "_active_cycle_id", 0) or 0), symbol=decision.symbol)
    try:
        orch.logger.info("")
        orch.logger.debug("------------------------------------------------------------------------")
        orch.logger.debug("INDICATORS | %s %s | close=%.2f", decision.symbol, tf, snapshot.close)
        orch.logger.debug(
            "  TENDENCIA    | EMA%d=%.2f | EMA%d=%.2f | EMA%d=%.2f | EMA%d=%.2f | EMA%d=%.2f",
            cfg.ema_ultra_fast,
            snapshot.ema_5,
            cfg.ema_fast,
            snapshot.ema_9,
            cfg.ema_mid,
            snapshot.ema_20,
            cfg.ema_mid_alt,
            snapshot.ema_21,
            cfg.ema_slow,
            snapshot.ema_50,
        )
        orch.logger.debug(
            "  INCLINACAO   | spread=%.2fATR | sl%d=%.2f | sl%d=%.2f | sl%d=%.2f",
            snapshot.ema_spread_atr,
            cfg.ema_fast,
            snapshot.ema9_slope,
            cfg.ema_mid,
            snapshot.ema20_slope,
            cfg.ema_slow,
            snapshot.ema50_slope,
        )
        orch.logger.debug(
            "  MOMENTUM     | RSI%d=%.2f | RSI%d=%.2f | MACD=%.2f | sig=%.2f | hist=%+.2f | dHist=%+.2f",
            cfg.rsi_fast,
            snapshot.rsi_7,
            cfg.rsi_slow,
            snapshot.rsi_14,
            snapshot.macd,
            snapshot.macd_signal,
            snapshot.macd_hist,
            snapshot.macd_hist_delta,
        )
        orch.logger.debug(
            "  DIRECAO      | ADX%d=%.2f (+DI=%.2f -DI=%.2f dDI=%+.2f)",
            cfg.adx_fast,
            snapshot.adx_14,
            snapshot.plus_di_14,
            snapshot.minus_di_14,
            snapshot.di_diff_14,
        )
        orch.logger.debug(
            "  DIRECAO      | ADX%d=%.2f (+DI=%.2f -DI=%.2f dDI=%+.2f)",
            cfg.adx_slow,
            snapshot.adx_20,
            snapshot.plus_di_20,
            snapshot.minus_di_20,
            snapshot.di_diff_20,
        )
        orch.logger.debug(
            "  OSCILADORES  | CCI%d=%.2f | CMO%d=%.2f | Stoch=%.2f/%.2f | WR%d=%.2f",
            cfg.cci_period,
            snapshot.cci_14,
            cfg.cmo_period,
            snapshot.cmo_14,
            snapshot.stoch_k,
            snapshot.stoch_d,
            cfg.williams_r_period,
            snapshot.williams_r_14,
        )
        orch.logger.debug(
            "  VARIACAO     | ROC%d=%.2f | ROC%d=%.2f",
            cfg.roc_fast_period,
            snapshot.roc_3,
            cfg.roc_period,
            snapshot.roc_14,
        )
        orch.logger.debug(
            "  VOLATILIDADE | BB%%B=%.2f | BBw=%.2f%% | KC%%B=%.2f",
            snapshot.bollinger_pct_b,
            snapshot.bollinger_width * 100.0,
            snapshot.keltner_pct_b,
        )
        orch.logger.debug(
            "  AMPLITUDE    | ATR%d=%.2f | ATR%d=%.2f | ratio=%.2f | sqz=%.0f",
            cfg.atr_fast,
            snapshot.atr_14,
            cfg.atr_slow,
            snapshot.atr_50,
            snapshot.atr_ratio,
            snapshot.squeeze,
        )
        orch.logger.debug(
            "  ESTRUTURA    | Hurst%d=%.2f | ER%d=%.2f | Z%d=%.2f | dEMA%d=%+.2fATR",
            cfg.hurst_window,
            snapshot.hurst_14,
            cfg.er_period,
            snapshot.efficiency_ratio,
            cfg.zscore_window,
            snapshot.session_zscore,
            cfg.ema_mid,
            snapshot.ema20_dist_atr,
        )
        orch.logger.debug(
            "  VELA         | CLV=%+.2f | body=%.2fATR | wick=%.2f/%.2f | dir=%+.2f | streak=%+.2f",
            snapshot.clv,
            snapshot.body_atr,
            snapshot.upper_wick_atr,
            snapshot.lower_wick_atr,
            snapshot.candle_dir,
            snapshot.streak,
        )
        orch.logger.info(
            "LAYA_DECISION | %s %s | dir=%s | score_call=%.2f%% | score_put=%.2f%% | score_lado=%.2f | conf=%.2f",
            decision.symbol,
            tf,
            decision.direction.name,
            decision.prob_call * 100.0,
            decision.prob_put * 100.0,
            decision.probability,
            decision.confidence,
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
