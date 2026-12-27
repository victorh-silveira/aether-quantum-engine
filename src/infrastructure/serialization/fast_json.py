"""Serializacao JSON canonica baseada na biblioteca padrao."""

from __future__ import annotations

import json
from typing import Any


def dumps(obj: Any) -> str:
    """Serializa objeto para string JSON compacta."""
    return json.dumps(obj, separators=(",", ":"))


def dump_bytes(obj: Any) -> bytes:
    """Serializa objeto para bytes UTF-8 JSON compactos."""
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


def loads(data: str | bytes) -> Any:
    """Desserializa payload JSON a partir de string ou bytes."""
    return json.loads(data)


def is_orjson_available() -> bool:
    """Indica que orjson nao e dependencia do runtime; usa stdlib json."""
    return False


__all__ = ["dump_bytes", "dumps", "is_orjson_available", "loads"]
