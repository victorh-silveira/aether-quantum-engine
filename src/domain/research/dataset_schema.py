"""Schema fechado e contabilizacao de fronteiras do dataset contratual (Fase 2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any


DATASET_SCHEMA_VERSION = "dataset-m1-v2"

TABLE_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "decisions": (
        "boundary_epoch",
        "symbol",
        "feature_version",
        "feature_hash",
        "rubric_version",
        "rubric_hash",
        "narrative_hash",
        "score_call",
        "score_put",
        "direction",
        "decision_reason",
        "eligible",
    ),
    "quotes": (
        "boundary_epoch",
        "symbol",
        "quote_requested_at_epoch",
        "quote_captured_at_epoch",
        "payout_net_call",
        "payout_net_put",
        "ask_call",
        "ask_put",
        "spot_call",
        "spot_put",
        "quote_valid",
    ),
    "ticks": (
        "boundary_epoch",
        "symbol",
        "entry_tick_epoch",
        "entry_tick",
        "exit_tick_epoch",
        "exit_tick",
        "ticks_complete",
    ),
    "labels": (
        "boundary_epoch",
        "symbol",
        "proxy_label",
        "official_label",
        "tie_rule",
        "eligible",
        "ineligible_reason",
    ),
    "executions": (
        "boundary_epoch",
        "symbol",
        "contract_id",
        "action",
        "stake",
        "payout",
        "settled",
        "pnl",
        "slippage_atr",
        "execution_reason",
    ),
}

_VALID_LABELS = frozenset({"CALL", "PUT", "EMPATE"})


def validate_table_rows(
    table: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    allow_duplicates: bool = True,
) -> None:
    """Valida colunas obrigatorias, finitude numerica, duplicidades e rotulos validos por tabela."""
    if table not in TABLE_REQUIRED_COLUMNS:
        raise ValueError(f"Tabela desconhecida no schema: {table}")
    required = TABLE_REQUIRED_COLUMNS[table]
    seen_epochs: set[int] = set()
    dup_epochs: set[int] = set()
    for idx, row in enumerate(rows):
        missing = [col for col in required if col not in row]
        if missing:
            raise ValueError(f"Colunas obrigatorias ausentes em {table}[{idx}]: {missing}")
        if not allow_duplicates and table == "decisions":
            ep = int(row["boundary_epoch"])
            if ep in seen_epochs:
                dup_epochs.add(ep)
            seen_epochs.add(ep)
        for key, val in row.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and not isfinite(float(val)):
                raise ValueError(f"Valor nao finito em {table}[{idx}].{key}: {val!r}")
        if table == "labels":
            for label_key in ("proxy_label", "official_label"):
                label_val = row.get(label_key)
                if label_val is not None and label_val not in _VALID_LABELS:
                    raise ValueError(f"Rotulo invalido em {table}[{idx}].{label_key}: {label_val!r}")
    if dup_epochs:
        raise ValueError(f"Fronteiras duplicadas em {table}: {sorted(dup_epochs)}")


def calendar_expected_boundaries(
    start_epoch_utc: int,
    end_epoch_utc: int,
    *,
    period_seconds: int = 60,
) -> tuple[int, ...]:
    """Gera fronteiras esperadas pelo calendario UTC sem mascaramento."""
    if period_seconds <= 0:
        raise ValueError("period_seconds deve ser positivo")
    if end_epoch_utc < start_epoch_utc:
        raise ValueError("end_epoch_utc nao pode ser menor que start_epoch_utc")
    rem = start_epoch_utc % period_seconds
    first = start_epoch_utc if rem == 0 else start_epoch_utc + (period_seconds - rem)
    return tuple(range(first, end_epoch_utc + 1, period_seconds))


@dataclass(frozen=True, slots=True)
class BoundaryAccounting:
    """Contabilidade auditavel de fronteiras esperadas, observadas, ausentes e duplicadas."""

    expected_boundaries: int
    observed_boundaries: int
    missing_boundaries: int
    duplicate_boundaries: int
    ineligible_boundaries: int
    eligible_missing_boundaries: int


def compute_boundary_accounting(
    expected: Sequence[int],
    decision_rows: Sequence[Mapping[str, Any]],
) -> BoundaryAccounting:
    """Separa fronteiras observadas, ausentes, duplicadas e inelegiveis sem mascarar lacunas."""
    expected_set = {int(ep) for ep in expected}
    counts: dict[int, int] = {}
    ineligible_epochs: set[int] = set()
    for row in decision_rows:
        ep = int(row["boundary_epoch"])
        counts[ep] = counts.get(ep, 0) + 1
        if row.get("eligible") is False:
            ineligible_epochs.add(ep)
    observed = sum(1 for ep in expected_set if ep in counts)
    duplicates = sum(cnt - 1 for cnt in counts.values() if cnt > 1)
    missing = len(expected_set) - observed
    ineligible = len(ineligible_epochs & expected_set)
    return BoundaryAccounting(
        expected_boundaries=len(expected_set),
        observed_boundaries=observed,
        missing_boundaries=missing,
        duplicate_boundaries=duplicates,
        ineligible_boundaries=ineligible,
        eligible_missing_boundaries=missing,
    )
