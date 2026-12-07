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
from src.domain.models.market_data import Candle
from src.domain.models.trade import TradeDirection
from src.infrastructure.inference.laya_context import encode_laya_context, validate_laya_usage
from src.infrastructure.inference.laya_narrative import build_technical_narrative


_SENSITIVE_KEYS = frozenset({"token", "api_token", "pat", "secret", "password", "dsn", "key", "app_id"})
_INFRA_SETTINGS_KEYS = frozenset(
    {
        "infra",
        "api_config",
        "logging",
        "telemetry",
        "orchestrator",
        "orchestrator_timing_config",
        "data_handler",
    }
)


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


_LAYA_QUESTIONS = {
    "direction": {
        "type": "choice",
        "instructions": "Evaluate the M5 candle microstructure and immediate momentum in `analysis`: will the next 5-minute candle of R_10 close higher (CALL) or lower (PUT)?",
        "criteria": {
            "CALL": "Fresh unexhausted bullish impulse in `analysis` (positive CLV close near high without heavy upper wick, rising short EMA5/EMA9 slope or positive MACD delta, or oversold bounce inside macro uptrend) with room before upper Keltner exhaustion.",
            "PUT": "Fresh unexhausted bearish impulse in `analysis` (negative CLV close near low without heavy lower wick, falling short EMA5/EMA9 slope or negative MACD delta, or overbought rejection inside macro downtrend) with room before lower Keltner exhaustion.",
        },
    }
}


def sanitize_settings_context(config: dict[str, Any]) -> dict[str, Any]:
    """Remove credenciais e campos sensiveis do settings.json antes de enviar ao Laya."""

    def _clean(obj: Any) -> Any:
        """Percorre dicionarios e listas removendo chaves sensiveis."""
        if isinstance(obj, dict):
            return {
                k: _clean(v) for k, v in obj.items() if not any(secret in str(k).lower() for secret in _SENSITIVE_KEYS)
            }
        if isinstance(obj, list):
            return [_clean(item) for item in obj]
        return obj

    return _clean(config)


def _compact_trading_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Mantem apenas parametros minimos de trading no contexto Laya."""
    cfg = sanitize_settings_context({k: v for k, v in (config or {}).items() if k not in _INFRA_SETTINGS_KEYS})
    params = cfg.get("risk_management", {}).get("params", {})
    return {
        "duration_m": int(params.get("duration", 5) or 5),
    }


def _format_candles_summary(candles: list[Candle], limit: int = 8) -> list[dict[str, float | str]]:
    """Formata fechamentos, deltas e pavios das ultimas velas fechadas."""
    tail = candles[-max(1, limit) :]
    total = len(tail)
    return [
        {
            "t": f"t-{total - 1 - idx}" if idx < total - 1 else "t0",
            "c": round(bar.close, 2),
            "d": round(bar.close - bar.open, 2),
            "u": round(bar.high - max(bar.open, bar.close), 2),
            "l": round(min(bar.open, bar.close) - bar.low, 2),
            "clv": round(((bar.close - bar.low) - (bar.high - bar.close)) / (bar.high - bar.low), 2)
            if (bar.high - bar.low) > 1e-12
            else 0.0,
        }
        for idx, bar in enumerate(tail)
    ]


def build_laya_state(symbol: str, candles: list[Candle], indicators: dict, settings: dict, limit: int = 8) -> dict:
    """Monta a entrada causal comum ao dataset e ao motor de execucao."""
    tail = candles[-max(1, limit) :]
    return {
        "analysis": build_technical_narrative(symbol, indicators, tail, config=settings),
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
            if isinstance(instr, str) and "higher (CALL) or lower (PUT)" in instr:
                updated["instructions"] = instr.replace("higher (CALL) or lower (PUT)", "lower (PUT) or higher (CALL)")
            reversed_q[q_name] = updated
        else:
            reversed_q[q_name] = q_body
    return reversed_q


_LAYA_QUESTIONS_REVERSED = reverse_direction_questions(_LAYA_QUESTIONS)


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
    ) -> None:
        self.model_id = model_id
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
        self._agent = laya.load(self.model_id, device=resolved_device, vegaml=False)
        return self._agent

    def _predict_sync(
        self,
        symbol: str,
        candles: list[Candle],
        indicators: dict[str, float],
        settings_context: dict[str, Any],
    ) -> LayaDecision:
        """Executa inferencia simetrica (CALL/PUT + PUT/CALL) para eliminar vies posicional."""
        agent = self._ensure_agent()
        state = build_laya_state(symbol, candles, indicators, settings_context, self.context_candles)
        context, max_len_cp, signature = encode_laya_context(agent, state, _LAYA_QUESTIONS)
        _, max_len_pc, _ = encode_laya_context(agent, state, _LAYA_QUESTIONS_REVERSED)
        max_len = max(max_len_cp, max_len_pc)
        t0 = time.perf_counter()
        raw_cp = agent.system_one(context, _LAYA_QUESTIONS, max_len=max_len)
        raw_pc = agent.system_one(context, _LAYA_QUESTIONS_REVERSED, max_len=max_len)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage = validate_laya_usage(raw_cp)
        validate_laya_usage(raw_pc)
        self.last_context_tokens = int(usage.get("state_tokens") or 0)
        self.last_context_dropped = int(usage.get("state_tokens_dropped", 0) or 0)
        logging.getLogger("AETH").info(
            "LAYA_CONTEXT | %s g=300s bars=%d epoch=%d sig=%s tokens=%s dropped=%s max_len=%d",
            symbol,
            len(candles),
            candles[-1].epoch,
            signature,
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
            model_version=self.model_version,
        )

    async def decide(
        self,
        symbol: str,
        candles: list[Candle],
        indicators: dict[str, float],
        settings_context: dict[str, Any],
    ) -> LayaDecision:
        """Executa decisao do Laya fora do event loop asyncio."""
        return await asyncio.to_thread(self._predict_sync, symbol, candles, indicators, settings_context)

    def _warmup_sync(self) -> None:
        """Carrega e aquece o modelo Laya em shape realista para evitar pico de latencia no ciclo 1."""
        agent = self._ensure_agent()
        warmup_payload = json.dumps(
            {"warmup": True, "analysis": "R_10 M5 trend momentum oscillators volatility " * 25},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        agent.system_one(warmup_payload, _LAYA_QUESTIONS, max_len=740)

    async def warmup(self) -> None:
        """Executa warmup assincrono do modelo Laya sem bloquear o event loop."""
        await asyncio.to_thread(self._warmup_sync)
