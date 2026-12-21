"""Cobertura da auditoria M1 sem atribuir resultados aos ciclos ausentes."""

from collections import Counter
from statistics import median
from typing import Any


def window_coverage(rows: list[dict[str, Any]], start: int, end: int) -> dict[str, Any]:
    """Resume fronteiras ausentes, desfechos observados e latência de captura."""
    items = [row for row in rows if start <= row["epoch"] < end]
    expected = (end - start) // 60
    paired = [row for row in items if row.get("reference") is not None and row.get("candidate") is not None]
    delay = sorted(row["reference"]["latency"] for row in paired if "latency" in row["reference"])
    return {
        "expected": expected,
        "recorded": len(items),
        "absent": expected - len(items),
        "paired": len(paired),
        "recorded_without_pair": len(items) - len(paired),
        "demo_status": dict(Counter(row.get("demo_status") or "desconhecido" for row in items)),
        "shadow_gaps": dict(Counter(row["shadow_gap"] for row in items if row.get("shadow_gap"))),
        "shadow_delay_samples": len(delay),
        "shadow_delay_p50_s": median(delay) if delay else None,
        "shadow_delay_max_s": delay[-1] if delay else None,
    }
