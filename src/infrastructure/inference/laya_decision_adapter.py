"""Adapter de inferencia continua via Laya System 1 em GPU CUDA ou CPU."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
import warnings
from typing import Any

from src.domain.models.laya_decision import LayaDecision
from src.domain.models.laya_execution import laya_contract_duration_seconds, laya_cycle_granularity
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.inference.laya_context import (
    _INFRA_SETTINGS_KEYS,
    encode_laya_context,
    rubric_version,
    sanitize_settings_context,
    validate_laya_usage,
)
from src.infrastructure.inference.laya_fingerprint import laya_model_version
from src.infrastructure.inference.laya_narrative import build_technical_narrative
from src.infrastructure.inference.laya_rubric import contract_questions, laya_questions, neutral_analysis


def _finite_probability(value: Any, default: float = 0.5) -> float:
    """Preserva zero legitimo e sinaliza fallback para valores invalidos."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        logging.getLogger("AETH").warning("LAYA_RESPONSE | probabilidade invalida; fallback=%.2f", default)
        return default
    return number


_LAYA_QUESTIONS = laya_questions(60)


def _compact_trading_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Mantem apenas parametros minimos de trading no contexto Laya."""
    cfg = sanitize_settings_context({k: v for k, v in (config or {}).items() if k not in _INFRA_SETTINGS_KEYS})
    return {
        "duration_m": laya_contract_duration_seconds(cfg) // 60,
        "signal_period_seconds": laya_cycle_granularity(config),
    }


def _format_candles_summary(candles: list[Candle], limit: int = 8) -> list[dict[str, float | str]]:
    """Formata fechamentos, deltas e pavios das ultimas velas fechadas."""
    tail = candles[-max(1, limit) :]
    total = len(tail)
    return [
        {
            "t": f"t-{total - 1 - idx}" if idx < total - 1 else "t0",
            "c": round(bar.close, 3),
            "d": round(bar.close - bar.open, 3),
            "u": round(bar.high - max(bar.open, bar.close), 3),
            "l": round(min(bar.open, bar.close) - bar.low, 3),
            "clv": round(((bar.close - bar.low) - (bar.high - bar.close)) / (bar.high - bar.low), 2)
            if (bar.high - bar.low) > 1e-12
            else 0.0,
        }
        for idx, bar in enumerate(tail)
    ]


def build_laya_state(
    symbol: str, candles: list[Candle], indicators: dict, settings: dict, limit: int = 8, *, contract: bool = False
) -> dict:
    """Monta a entrada causal comum ao dataset e ao motor de execucao."""
    tail = candles[-max(1, limit) :]
    return {
        "analysis": neutral_analysis(indicators)
        if contract
        else build_technical_narrative(symbol, indicators, tail, config=settings),
        "recent_candles": _format_candles_summary(candles, limit),
        "settings": _compact_trading_settings(settings),
    }


def _extract_choice_probs(
    raw: dict[str, Any], indicators: dict[str, float]
) -> tuple[TradeDirection, float, float, float]:
    """Extrai direcao binaria continua (nunca SKIP) e probabilidades normalizadas."""
    answers = raw.get("answers") if isinstance(raw.get("answers"), dict) else {}
    entry = answers.get("direction") if isinstance(answers.get("direction"), dict) else {}
    dir_probs = entry.get("probabilities") if isinstance(entry.get("probabilities"), dict) else {}
    if not dir_probs:
        probs_map = raw.get("probabilities") or {}
        dir_probs = probs_map.get("direction") if isinstance(probs_map, dict) else {}
    if not isinstance(dir_probs, dict):
        dir_probs = {}
    try:
        p_call = float(dir_probs["CALL"])
        p_put = float(dir_probs["PUT"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("LAYA_RESPONSE par CALL/PUT ausente ou invalido") from exc
    if isinstance(dir_probs["CALL"], bool) or isinstance(dir_probs["PUT"], bool):
        raise ValueError("LAYA_RESPONSE score booleano em CALL/PUT")
    total = p_call + p_put
    if not (0.0 <= p_call <= 1.0 and 0.0 <= p_put <= 1.0 and total > 1e-12):
        raise ValueError("LAYA_RESPONSE par CALL/PUT invalido")
    p_call /= total
    p_put /= total
    raw_conf = entry.get("answer_confidence", entry.get("confidence"))
    if raw_conf is None:
        conf_map = raw.get("confidence") or {}
        raw_conf = conf_map.get("direction") if isinstance(conf_map, dict) else None
    conf = _finite_probability(raw_conf, max(p_call, p_put)) if raw_conf is not None else max(p_call, p_put)
    if p_call == p_put:
        ema20 = float(indicators.get("ema_20", 0.0))
        ema50 = float(indicators.get("ema_50", 0.0))
        direction = TradeDirection.CALL if ema20 >= ema50 else TradeDirection.PUT
    else:
        direction = TradeDirection.CALL if p_call > p_put else TradeDirection.PUT
    return direction, p_call, p_put, conf


def reverse_direction_questions(questions: dict[str, Any]) -> dict[str, Any]:
    """Inverte a ordem das opcoes e instrucoes para inferencia simetrica."""
    reversed_q: dict[str, Any] = {}
    for q_name, q_body in questions.items():
        if isinstance(q_body, dict) and isinstance(q_body.get("criteria"), dict):
            crit_items = list(q_body["criteria"].items())
            updated = {**q_body, "criteria": dict(reversed(crit_items))}
            instr = updated.get("instructions")
            if isinstance(instr, str):
                forward, backward = "higher (CALL) or lower (PUT)", "lower (PUT) or higher (CALL)"
                if forward in instr:
                    updated["instructions"] = instr.replace(forward, backward)
                elif backward in instr:
                    updated["instructions"] = instr.replace(backward, forward)
            reversed_q[q_name] = updated
        else:
            reversed_q[q_name] = q_body
    return reversed_q


_LAYA_QUESTIONS_REVERSED = reverse_direction_questions(_LAYA_QUESTIONS)
LAYA_RUBRIC_VERSION = rubric_version(_LAYA_QUESTIONS, _LAYA_QUESTIONS_REVERSED)


def average_symmetric_probs(
    raw_cp: dict[str, Any],
    raw_pc: dict[str, Any],
    indicators: dict[str, float],
) -> tuple[TradeDirection, float, float, float]:
    """Combina passadas CALL/PUT e PUT/CALL pela media exata com desempate deterministico."""
    _, pc1, pp1, c1 = _extract_choice_probs(raw_cp if isinstance(raw_cp, dict) else {}, indicators)
    _, pc2, pp2, c2 = _extract_choice_probs(raw_pc if isinstance(raw_pc, dict) else {}, indicators)
    p_call = (pc1 + pc2) / 2.0
    p_put = (pp1 + pp2) / 2.0
    conf = (c1 + c2) / 2.0
    if p_call == p_put:
        direction = (
            TradeDirection.CALL
            if float(indicators.get("ema_20", 0.0)) >= float(indicators.get("ema_50", 0.0))
            else TradeDirection.PUT
        )
    else:
        direction = TradeDirection.CALL if p_call > p_put else TradeDirection.PUT
    return direction, p_call, p_put, conf


class LayaDecisionAdapter:
    """Adapter de decisao binaria continua usando laya.load(..., vegaml=False)."""

    def __init__(
        self,
        model_id: str = "convaiinnovations/laya",
        device: str = "auto",
        context_candles: int = 8,
        agent: Any | None = None,
        revision: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.context_candles = max(1, int(context_candles))
        self._agent = agent
        self.model_version = model_id

    def _ensure_agent(self) -> Any:
        """Carrega o modelo Laya pre-treinado sob demanda com suporte a CUDA."""
        if self._agent is not None:
            return self._agent
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TQDM_DISABLE", "1")
        warnings.filterwarnings(
            "ignore",
            message=r"laya: this checkpoint ships invalid temperatures.*",
            category=RuntimeWarning,
        )
        import laya  # noqa: PLC0415
        import torch  # noqa: PLC0415

        resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        self.model_version = self.model_id
        revision_kwargs = {"revision": self.revision} if self.revision else {}
        self._agent = laya.load(self.model_id, device=resolved_device, vegaml=False, **revision_kwargs)
        return self._agent

    def _predict_sync(
        self,
        symbol: str,
        candles: list[Candle],
        indicators: dict[str, float],
        settings_context: dict[str, Any],
        *,
        contract: bool = False,
    ) -> LayaDecision:
        """Executa inferencia simetrica (CALL/PUT + PUT/CALL) para eliminar vies posicional."""
        agent = self._ensure_agent()
        state = build_laya_state(symbol, candles, indicators, settings_context, self.context_candles, contract=contract)
        period = laya_cycle_granularity(settings_context)
        questions = contract_questions() if contract else laya_questions(period)
        reversed_questions = reverse_direction_questions(questions)
        rubric = rubric_version(questions, reversed_questions)
        context, max_len_cp, signature = encode_laya_context(agent, state, questions)
        version = laya_model_version(self.model_id, self.revision, settings_context, rubric)
        _, max_len_pc, _ = encode_laya_context(agent, state, reversed_questions)
        max_len = max(max_len_cp, max_len_pc)
        t0 = time.perf_counter()
        raw_cp = agent.system_one(context, questions, max_len=max_len)
        raw_pc = agent.system_one(context, reversed_questions, max_len=max_len)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage = validate_laya_usage(raw_cp)
        validate_laya_usage(raw_pc)
        if contract:
            gap = abs(_extract_choice_probs(raw_cp, indicators)[1] - _extract_choice_probs(raw_pc, indicators)[1])
            indicators = {**indicators, "order_gap": gap}
        else:
            self.model_version = version
            self.last_context_tokens = int(usage.get("state_tokens") or 0)
            self.last_context_dropped = int(usage.get("state_tokens_dropped", 0) or 0)
        event = "SHADOW_CONTEXT" if contract else "LAYA_CONTEXT"
        logging.getLogger("AETH").debug(
            "%s | %s g=%ds bars=%d epoch=%d", event, symbol, period, len(candles), candles[-1].epoch
        )
        logging.getLogger("AETH").debug("%s | sig=%s rubric=%s", event, signature, rubric)
        logging.getLogger("AETH").debug(
            "%s | tokens=%s dropped=%s max_len=%d",
            event,
            usage.get("state_tokens"),
            usage.get("state_tokens_dropped", 0),
            max_len,
        )
        direction, p_call, p_put, conf = average_symmetric_probs(raw_cp, raw_pc, indicators)
        win_prob = p_call if direction is TradeDirection.CALL else p_put
        return LayaDecision(
            symbol=symbol,
            direction=direction,
            probability=win_prob,
            prob_call=p_call,
            prob_put=p_put,
            confidence=conf,
            latency_ms=latency_ms,
            indicators=dict(indicators),
            model_version=version,
            signal_signature=signature,
        )

    async def decide_contract(
        self, symbol: str, candles: list[Candle], indicators: dict[str, float], settings_context: dict[str, Any]
    ) -> LayaDecision:
        """Avalia a rubrica contratual fora do caminho de compras."""
        return await asyncio.to_thread(self._predict_sync, symbol, candles, indicators, settings_context, contract=True)

    async def decide(
        self,
        symbol: str,
        candles: list[Candle],
        indicators: dict[str, float],
        settings_context: dict[str, Any],
    ) -> LayaDecision:
        """Executa decisao do Laya fora do event loop asyncio."""
        return await asyncio.to_thread(self._predict_sync, symbol, candles, indicators, settings_context)

    def _warmup_sync(self, settings: dict[str, Any] | None = None) -> None:
        """Carrega e aquece o modelo Laya em shape realista para evitar pico de latencia no ciclo 1."""
        agent = self._ensure_agent()
        period = laya_cycle_granularity(settings or {"data_handler": {"micro_granularity": 60}})
        warmup_payload = json.dumps(
            {"warmup": True, "analysis": f"R_10 M{period // 60} trend momentum oscillators volatility " * 25},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        agent.system_one(warmup_payload, laya_questions(period), max_len=740)

    async def warmup(self, settings: dict[str, Any] | None = None) -> None:
        """Executa warmup assincrono do modelo Laya sem bloquear o event loop."""
        await asyncio.to_thread(self._warmup_sync, settings)
