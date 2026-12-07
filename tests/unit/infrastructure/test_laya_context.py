"""Regressoes do orcamento de contexto e da resposta de inferencia Laya."""

import json
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.infrastructure.inference.laya_context import encode_laya_context, rubric_version, validate_laya_usage
from src.infrastructure.inference.laya_decision_adapter import (
    _LAYA_QUESTIONS,
    _LAYA_QUESTIONS_REVERSED,
    LAYA_RUBRIC_VERSION,
    _extract_choice_probs,
    reverse_direction_questions,
)


_SHORT_QUESTIONS = {"direction": {"type": "choice", "instructions": "M5", "criteria": {"CALL": "up", "PUT": "down"}}}


class CharacterTokenizer:
    """Tokenizer deterministico para conferir orcamentos e limites sem pesos."""

    mask_token = "<mask>"
    mask_token_id = 1
    cls_token_id = 2
    sep_token_id = 3

    def __call__(self, text, **kwargs):
        """Mapeia caracteres e respeita o limite explicito das opcoes."""
        ids = [ord(c) for c in text]
        return {"input_ids": ids[: kwargs["max_length"]] if kwargs.get("truncation") else ids}


def context_agent(capacity=8192):
    """Fornece a interface do encoder real usada pelo orcamento."""
    return SimpleNamespace(
        tok=CharacterTokenizer(),
        cfg={"head_max_len": 192},
        model=SimpleNamespace(encoder=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=capacity))),
    )


def test_context_budget_preserves_full_state_and_changes_signature():
    state = {"indicators": {"ema_20": 1.0}, "recent_candles": [{"epoch": i} for i in range(12)]}
    text, required, signature = encode_laya_context(context_agent(), state, _SHORT_QUESTIONS)
    assert json.loads(text) == state
    assert required > len(text)
    assert encode_laya_context(context_agent(required), state, _SHORT_QUESTIONS)[1] == required
    with pytest.raises(ValueError, match="excede capacidade"):
        encode_laya_context(context_agent(required - 1), state, _SHORT_QUESTIONS)
    state["indicators"]["ema_20"] = 2.0
    assert encode_laya_context(context_agent(), state, _SHORT_QUESTIONS)[2] != signature


def test_frozen_rubric_identifies_both_ordered_passes():
    """Ancora a versao comparada no replay e distingue mudancas na ordem ou no texto."""
    assert LAYA_RUBRIC_VERSION == "fc6f86c0c3cedccd"
    assert rubric_version(_LAYA_QUESTIONS_REVERSED, _LAYA_QUESTIONS) != LAYA_RUBRIC_VERSION
    changed = deepcopy(_LAYA_QUESTIONS)
    changed["direction"]["criteria"]["PUT"] += "!"
    assert rubric_version(changed, _LAYA_QUESTIONS_REVERSED) != LAYA_RUBRIC_VERSION


@pytest.mark.parametrize("part", ["instructions", "CALL", "PUT"])
def test_incomplete_rubric_rejected_before_inference_in_both_orders(part):
    """Detecta o corte nativo por opcao ou por orcamento total de instrucao."""
    questions = deepcopy(_SHORT_QUESTIONS)
    if part == "instructions":
        questions["direction"]["instructions"] = "s" * 200
    else:
        questions["direction"]["criteria"][part] = "x" * 48
    for order in (questions, reverse_direction_questions(questions)):
        with pytest.raises(ValueError, match="rubrica truncada"):
            encode_laya_context(context_agent(), {}, order)


def test_checkpoint_tokenizer_preserves_both_rubric_orders():
    """Usa o tokenizer fixado pelo experimento e em CI baixa somente seus dois arquivos."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoTokenizer

    local_only = os.environ.get("GITHUB_ACTIONS") != "true"
    try:
        files = [
            hf_hub_download(
                "convaiinnovations/laya",
                filename="tokenizer/" + name,
                revision="ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
                local_files_only=local_only,
            )
            for name in ("tokenizer.json", "tokenizer_config.json")
        ]
    except LocalEntryNotFoundError:
        if not local_only:
            raise
        pytest.skip("Tokenizer do checkpoint ausente do cache local")
    agent = context_agent()
    agent.tok = AutoTokenizer.from_pretrained(Path(files[0]).parent, local_files_only=True)
    for order in (_LAYA_QUESTIONS, _LAYA_QUESTIONS_REVERSED):
        _, required, _ = encode_laya_context(agent, {}, order)
        assert required == len(agent.tok("{}", add_special_tokens=False)["input_ids"]) + 130 + 1
        counts = {
            side: len(agent.tok(f" {side}: {rule}", add_special_tokens=False)["input_ids"])
            for side, rule in order["direction"]["criteria"].items()
        }
        assert counts == {"CALL": 41, "PUT": 45}


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {},
        {"usage": {}},
        {"usage": {"truncated": True}},
        {"usage": {"truncated": False, "state_tokens_dropped": 1}},
    ],
)
def test_invalid_usage_never_becomes_valid_decision(raw):
    with pytest.raises(ValueError, match="LAYA_CONTEXT"):
        validate_laya_usage(raw)


def test_usage_and_zero_probabilities(caplog):
    assert validate_laya_usage({"usage": {"truncated": False}}) == {"truncated": False}
    _, p_call, p_put, conf = _extract_choice_probs(
        {"answers": {"direction": {"probabilities": {"CALL": 0.0, "PUT": 1.0}, "confidence": "bad"}}}, {}
    )
    assert (p_call, p_put, conf) == (0.0, 1.0, 1.0)
    assert "fallback" in caplog.text
    for probabilities in ({"CALL": 0, "PUT": 0}, {"CALL": 0.1}):
        with pytest.raises(ValueError, match="LAYA_RESPONSE"):
            _extract_choice_probs({"probabilities": {"direction": probabilities}}, {})
    assert (
        _extract_choice_probs(
            {"probabilities": {"direction": {"CALL": 0.5000000001, "PUT": 0.5}}}, {"ema_20": 0, "ema_50": 1}
        )[0].name
        == "CALL"
    )
