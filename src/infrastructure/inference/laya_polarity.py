"""Execucao simetrica e espelhamento de polaridade para inferencia Laya."""

from __future__ import annotations

import time
from typing import Any

from src.domain.features.feature_vector import FeatureVector
from src.domain.indicators.technical_indicators import compute_indicators
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.domain.services.candle_mirror import combine_polarity_probs, mirror_candles
from src.infrastructure.inference.laya_context import encode_laya_context, validate_laya_usage
from src.infrastructure.inference.laya_state_builder import build_laya_state


def run_symmetric_pass(
    agent: Any,
    state: dict[str, Any],
    questions: dict[str, Any],
    reversed_questions: dict[str, Any],
    encode_fn: Any = encode_laya_context,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str, int, float]:
    """Executa inferencia nas duas ordens (CALL/PUT e PUT/CALL) validando uso de tokens."""
    context, max_len_cp, signature = encode_fn(agent, state, questions)
    _, max_len_pc, _ = encode_fn(agent, state, reversed_questions)
    max_len = max(max_len_cp, max_len_pc)
    t0 = time.perf_counter()
    raw_cp = agent.system_one(context, questions, max_len=max_len)
    raw_pc = agent.system_one(context, reversed_questions, max_len=max_len)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    usage = validate_laya_usage(raw_cp)
    validate_laya_usage(raw_pc)
    return raw_cp, raw_pc, usage, signature, max_len, latency_ms


def maybe_apply_polarity_mirror(
    agent: Any,
    symbol: str,
    candles: list[Candle],
    settings_context: dict[str, Any],
    context_candles: int,
    questions: dict[str, Any],
    reversed_questions: dict[str, Any],
    *,
    contract: bool,
    direction: TradeDirection,
    p_call: float,
    p_put: float,
    conf: float,
    raw_ind: dict[str, float],
    latency_ms: float,
    average_fn: Any,
    encode_fn: Any = encode_laya_context,
) -> tuple[TradeDirection, float, float, float, float]:
    """Aplica passada espelhada quando `laya.polarity_symmetric` estiver ativo."""
    laya_cfg = settings_context.get("laya") if isinstance(settings_context, dict) else None
    if not (isinstance(laya_cfg, dict) and bool(laya_cfg.get("polarity_symmetric", False)) and len(candles) >= 51):
        return direction, p_call, p_put, conf, latency_ms
    mirrored = mirror_candles(candles)
    mirr_ind = compute_indicators(mirrored, settings_context).to_dict()
    fv_m = FeatureVector.from_canonical_or_legacy(mirr_ind, strict_canonical=True, strict_legacy=False)
    state_m = build_laya_state(symbol, mirrored, fv_m, settings_context, context_candles, contract=contract)
    raw_cp_m, raw_pc_m, _, _, _, lat_m = run_symmetric_pass(agent, state_m, questions, reversed_questions, encode_fn)
    _, p_call_m, p_put_m, conf_m = average_fn(raw_cp_m, raw_pc_m, dict(fv_m.to_canonical_dict()))
    ema_mid = float(raw_ind.get("ema_15", raw_ind.get("ema_20", 0.0)))
    ema_slow = float(raw_ind.get("ema_50", 0.0))
    sym_dir, sym_call, sym_put, sym_conf = combine_polarity_probs(
        p_call, p_put, conf, p_call_m, p_put_m, conf_m, ema_mid=ema_mid, ema_slow=ema_slow
    )
    return sym_dir, sym_call, sym_put, sym_conf, latency_ms + lat_m
