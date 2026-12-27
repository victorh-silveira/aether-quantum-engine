"""Testes unitarios para o modulo de serializacao fast_json."""

from src.infrastructure.serialization import fast_json


def test_fast_json_roundtrip_primitives() -> None:
    """Valida serializacao e desserializacao de tipos primitivos."""
    data = {"int": 42, "float": 3.14159, "str": "1HZ75V", "bool": True, "none": None}
    serialized = fast_json.dumps(data)
    assert isinstance(serialized, str)
    assert fast_json.loads(serialized) == data


def test_fast_json_dump_bytes_and_loads() -> None:
    """Valida serializacao em bytes UTF-8 e leitura."""
    data = {"symbol": "1HZ75V", "cycle": 10, "metrics": [1.0, 2.0, 3.5]}
    raw_bytes = fast_json.dump_bytes(data)
    assert isinstance(raw_bytes, bytes)
    assert fast_json.loads(raw_bytes) == data


def test_fast_json_is_orjson_available_false() -> None:
    """Confirma ausencia de ramo opcional orjson nao declarado."""
    assert fast_json.is_orjson_available() is False
