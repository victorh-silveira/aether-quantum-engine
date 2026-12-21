"""Orcamento exato e identidade do contexto entregue ao Laya System 1."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def serialize_laya_state(state: dict) -> str:
    """Serializa de forma identica em treinamento e inferencia, sem arredondamento extra."""
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def rubric_version(questions: dict, reversed_questions: dict) -> str:
    """Identifica o texto e a ordem das duas passadas de inferencia."""
    payload = json.dumps([questions, reversed_questions], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _complete_head_size(tokenizer: Any, question: dict, head_limit: int) -> int:
    """Compara o cabecalho entregue pelo Laya aos IDs integrais de instrucao e opcoes."""
    from laya.common import build_head, encode_text, render_options  # noqa: PLC0415

    internal = {"t": question["type"], "ins": question["instructions"], "crit": question["criteria"]}
    head, _, _ = build_head(tokenizer, internal, head_limit)
    instruction = f"{question['type']} question: {question['instructions']}"
    tokens = encode_text(tokenizer, instruction, add_special_tokens=False)["input_ids"]
    expected = [tokenizer.cls_token_id, *tokens, tokenizer.sep_token_id]
    for option in render_options(internal):
        tokens = encode_text(tokenizer, " " + option, add_special_tokens=False)["input_ids"]
        expected.extend([tokenizer.mask_token_id, *tokens])
    expected.append(tokenizer.sep_token_id)
    if head != expected:
        raise ValueError("LAYA_CONTEXT rubrica truncada ou alterada no cabecalho")
    return len(head)


def encode_laya_context(agent: Any, state: dict, questions: dict) -> tuple[str, int, str]:
    """Serializa todo o estado e reserva pergunta e separadores sem truncamento."""
    from laya.common import encode_text  # noqa: PLC0415

    text = serialize_laya_state(state)
    token_count = len(encode_text(agent.tok, text, add_special_tokens=False)["input_ids"])
    head_limit = int(agent.cfg.get("head_max_len", 192))
    head_size = max(_complete_head_size(agent.tok, question, head_limit) for question in questions.values())
    required = token_count + head_size + 1
    capacity = int(agent.model.encoder.config.max_position_embeddings)
    if required > capacity:
        raise ValueError(f"LAYA_CONTEXT excede capacidade: tokens={required} capacidade={capacity}")
    signature = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return text, required, signature


def validate_laya_usage(raw: Any) -> dict:
    """Rejeita inferencia truncada ou sem comprovacao de consumo do contexto."""
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict) or "truncated" not in usage:
        raise ValueError("LAYA_CONTEXT resposta sem telemetria de truncamento")
    if usage["truncated"] or usage.get("state_tokens_dropped", 0):
        raise ValueError("LAYA_CONTEXT inferencia truncada; decisao invalida")
    return usage


_SENSITIVE_KEYS = frozenset({"token", "api_token", "pat", "secret", "password", "dsn", "key", "app_id"})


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
