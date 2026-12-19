"""Politica pura de dominio para SKIP configuravel sobre decisoes do Laya."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.domain.indicators.technical_indicators import IndicatorSnapshot
from src.domain.models.laya_decision import LayaDecision
from src.domain.models.trade import TradeDirection


@dataclass(frozen=True, slots=True)
class SkipVerdict:
    """Resultado da avaliacao de SKIP para o ciclo atual."""

    should_skip: bool
    reason: str


def laya_entry_delay_reason(config: dict[str, Any], delay_seconds: float | None) -> str:
    """Retorna motivo de veto se a janela de entrada configurada já venceu."""
    policy = (config or {}).get("laya", {}).get("skip_policy", {})
    max_delay = float(policy.get("max_entry_delay_seconds", 0.0) or 0.0)
    if policy.get("enabled", False) and max_delay > 0.0 and delay_seconds is not None and delay_seconds > max_delay:
        return f"atraso_vela({delay_seconds:.0f}s>{max_delay:.0f}s)"
    return ""


def evaluate_laya_skip(
    decision: LayaDecision,
    snapshot: IndicatorSnapshot,
    config: dict[str, Any],
    *,
    entry_delay_seconds: float | None = None,
) -> SkipVerdict:
    """Avalia filtros configuraveis de protecao sem alterar probabilidades do Laya."""
    policy = (config or {}).get("laya", {}).get("skip_policy", {})
    if not bool(policy.get("enabled", False)):
        return SkipVerdict(should_skip=False, reason="")
    if reason := laya_entry_delay_reason(config, entry_delay_seconds):
        return SkipVerdict(should_skip=True, reason=reason)
    sign = 1.0 if decision.direction == TradeDirection.CALL else -1.0
    min_prob = float(policy.get("min_probability", 0.0) or 0.0)
    trend_min_prob = float(policy.get("trend_min_probability", 0.0) or 0.0)
    trend_min_er = float(policy.get("trend_min_er", 0.0) or 0.0)
    has_trend_confluence = (
        trend_min_prob > 0.5
        and trend_min_er > 0.0
        and snapshot.efficiency_ratio >= trend_min_er
        and ((snapshot.ema_9 - snapshot.ema_20) * sign) > 0.0
        and (snapshot.di_diff_14 * sign) > 0.0
    )
    effective_min_prob = (
        trend_min_prob if has_trend_confluence and (min_prob <= 0.5 or trend_min_prob < min_prob) else min_prob
    )
    if effective_min_prob > 0.5 and decision.probability < effective_min_prob:
        return SkipVerdict(
            should_skip=True,
            reason=f"prob_abaixo_minimo({decision.probability * 100.0:.2f}%<{effective_min_prob * 100.0:.2f}%)",
        )
    max_prob = float(policy.get("max_probability", 0.0) or 0.0)
    if max_prob > 0.5 and decision.probability >= max_prob:
        return SkipVerdict(
            should_skip=True,
            reason=f"climax_probabilidade({decision.probability * 100.0:.2f}%>={max_prob * 100.0:.2f}%)",
        )
    min_body = float(policy.get("min_body_atr", 0.0) or 0.0)
    if min_body > 0.0 and snapshot.body_atr < min_body:
        return SkipVerdict(
            should_skip=True,
            reason=f"vela_doji(body={snapshot.body_atr:.2f}ATR<{min_body:.2f})",
        )
    max_z = float(policy.get("max_abs_zscore", 0.0) or 0.0)
    if max_z > 0.0 and abs(snapshot.session_zscore) > max_z:
        return SkipVerdict(
            should_skip=True,
            reason=f"zscore_extremo(|Z|={abs(snapshot.session_zscore):.2f}>{max_z:.2f})",
        )
    stoch_diff = snapshot.stoch_k - snapshot.stoch_d
    if (
        bool(policy.get("block_counter_momentum", False))
        and (snapshot.candle_dir * sign) < 0.0
        and ((snapshot.macd_hist_delta * sign) < 0.0 or (snapshot.macd_hist * sign) < 0.0 or (stoch_diff * sign) < 0.0)
    ):
        return SkipVerdict(should_skip=True, reason="contra_momentum_vela_e_macd")
    max_counter_body = float(policy.get("max_counter_body_atr", 0.0) or 0.0)
    if (
        max_counter_body > 0.0
        and (snapshot.candle_dir * sign) < 0.0
        and snapshot.body_atr >= max_counter_body
        and (snapshot.macd_hist_delta * sign) < 0.0
    ):
        return SkipVerdict(
            should_skip=True,
            reason=f"contra_impulso_forte(body={snapshot.body_atr:.2f}ATR>={max_counter_body:.2f})",
        )
    bb_margin = float(policy.get("bb_extreme_margin", 0.0) or 0.0)
    if bb_margin > 0.0 and (
        not policy.get("bb_extreme_requires_counter_candle", False) or snapshot.candle_dir * sign < 0.0
    ):
        is_overbought_call = sign > 0.0 and snapshot.bollinger_pct_b >= (1.0 - bb_margin)
        is_oversold_put = sign < 0.0 and snapshot.bollinger_pct_b <= bb_margin
        if is_overbought_call or is_oversold_put:
            return SkipVerdict(
                should_skip=True,
                reason=f"extremo_banda(BB%B={snapshot.bollinger_pct_b:.2f})",
            )
    if (
        bool(policy.get("block_strong_counter_trend", False))
        and (snapshot.candle_dir * sign) < 0.0
        and (snapshot.macd_hist_delta * sign) < 0.0
        and (snapshot.di_diff_14 * sign) < 0.0
    ):
        return SkipVerdict(should_skip=True, reason="contra_fluxo_triplo(vela+macd+di)")
    max_streak = int(policy.get("max_counter_streak", 0) or 0)
    if max_streak > 0 and (snapshot.streak * sign) <= -float(max_streak):
        return SkipVerdict(should_skip=True, reason=f"contra_streak({snapshot.streak:+.0f})")
    max_same = int(policy.get("max_same_streak", 0) or 0)
    if max_same > 0 and (snapshot.streak * sign) >= float(max_same):
        return SkipVerdict(should_skip=True, reason=f"exaustao_streak({snapshot.streak:+.0f})")
    max_wick = float(policy.get("max_counter_wick_atr", 0.0) or 0.0)
    if max_wick > 0.0:
        wick_bb_margin = float(policy.get("counter_wick_bb_margin", 0.0) or 0.0)
        in_bb_extreme = (
            wick_bb_margin <= 0.0
            or (sign > 0.0 and snapshot.bollinger_pct_b >= (1.0 - wick_bb_margin))
            or (sign < 0.0 and snapshot.bollinger_pct_b <= wick_bb_margin)
        )
        counter_wick = snapshot.upper_wick_atr if sign > 0.0 else snapshot.lower_wick_atr
        if in_bb_extreme and counter_wick >= max_wick and counter_wick > snapshot.body_atr:
            return SkipVerdict(should_skip=True, reason=f"pavio_rejeicao({counter_wick:.2f}ATR>={max_wick:.2f})")
    min_ratio = float(policy.get("min_atr_ratio", 0.0) or 0.0)
    max_ratio = float(policy.get("max_atr_ratio", 0.0) or 0.0)
    if (min_ratio > 0.0 and snapshot.atr_ratio < min_ratio) or (max_ratio > 0.0 and snapshot.atr_ratio > max_ratio):
        return SkipVerdict(should_skip=True, reason=f"volatilidade_anomala(ratio={snapshot.atr_ratio:.2f})")
    max_kc = float(policy.get("max_keltner_pct_b", 0.0) or 0.0)
    if max_kc > 0.0 and (
        (sign > 0.0 and snapshot.keltner_pct_b >= max_kc) or (sign < 0.0 and snapshot.keltner_pct_b <= (1.0 - max_kc))
    ):
        return SkipVerdict(should_skip=True, reason=f"exaustao_keltner(KC%B={snapshot.keltner_pct_b:.2f})")
    low_h = float(policy.get("low_hurst_threshold", 0.0) or 0.0)
    max_lh_body = float(policy.get("max_low_hurst_body_atr", 0.0) or 0.0)
    if (
        low_h > 0.0
        and max_lh_body > 0.0
        and snapshot.hurst_14 <= low_h
        and (snapshot.candle_dir * sign) > 0.0
        and snapshot.body_atr >= max_lh_body
    ):
        return SkipVerdict(
            should_skip=True,
            reason=f"impulso_esticado_range(H={snapshot.hurst_14:.2f},body={snapshot.body_atr:.2f}ATR)",
        )
    max_opp_streak = int(policy.get("max_macro_opposed_streak", 0) or 0)
    opp_spread = float(policy.get("macro_opposed_spread_atr", 0.0) or 0.0)
    if (
        max_opp_streak > 0
        and opp_spread > 0.0
        and (snapshot.streak * sign) >= float(max_opp_streak)
        and (snapshot.ema_spread_atr * sign) <= -opp_spread
    ):
        return SkipVerdict(
            should_skip=True,
            reason=f"exaustao_pullback_macro(streak={snapshot.streak:+.0f},spread={snapshot.ema_spread_atr:+.2f}ATR)",
        )
    lateral_adx = float(policy.get("lateral_max_adx_slow", 0.0) or 0.0)
    lateral_er = float(policy.get("lateral_max_er", 0.0) or 0.0)
    if (
        lateral_adx > 0.0
        and lateral_er > 0.0
        and snapshot.adx_20 < lateral_adx
        and snapshot.efficiency_ratio < lateral_er
    ):
        return SkipVerdict(
            should_skip=True,
            reason=(
                f"regime_lateral(ADX14={snapshot.adx_20:.2f}<{lateral_adx:.2f},"
                f"ER10={snapshot.efficiency_ratio:.2f}<{lateral_er:.2f})"
            ),
        )
    min_er = float(policy.get("min_efficiency_ratio", 0.0) or 0.0)
    if min_er > 0.0 and snapshot.efficiency_ratio < min_er:
        return SkipVerdict(
            should_skip=True,
            reason=f"ruido_er_baixo(ER10={snapshot.efficiency_ratio:.2f}<{min_er:.2f})",
        )
    ct_adx = float(policy.get("counter_trend_min_adx", 0.0) or 0.0)
    ct_di = float(policy.get("counter_trend_min_di_diff", 0.0) or 0.0)
    ct_er = float(policy.get("counter_trend_min_er", 0.0) or 0.0)
    if (
        ct_adx > 0.0
        and ct_di > 0.0
        and ct_er > 0.0
        and snapshot.adx_14 > ct_adx
        and (snapshot.di_diff_14 * sign) < -ct_di
        and snapshot.efficiency_ratio > ct_er
    ):
        return SkipVerdict(
            should_skip=True,
            reason=(
                f"contra_tendencia_forte(ADX10={snapshot.adx_14:.2f}>{ct_adx:.2f},"
                f"dDI={snapshot.di_diff_14:+.2f},ER10={snapshot.efficiency_ratio:.2f}>{ct_er:.2f})"
            ),
        )
    return SkipVerdict(should_skip=False, reason="")
