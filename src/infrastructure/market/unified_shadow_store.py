"""Persistencia JSONL atomica por fronteira/politica para sombra unificada."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.application.services.orchestrator.unified_shadow_engine import ShadowPolicyRecord


class UnifiedShadowStore:
    """Armazena e atualiza registros da sombra unificada em arquivo JSONL."""

    def __init__(self, path: Path) -> None:
        """Inicializa armazenamento apontando para o arquivo JSONL alvo."""
        self.path = Path(path)

    def load_records(self) -> list[dict[str, Any]]:
        """Le todos os registros persistidos em ordem de gravacao."""
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
        return rows

    def append_records(self, records: Sequence[ShadowPolicyRecord]) -> None:
        """Acrescenta novos registros JSONL validando finitude numerica."""
        if not records:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(r.to_dict(), allow_nan=False, sort_keys=True) for r in records]
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")

    def upsert_records(self, records: Sequence[ShadowPolicyRecord]) -> None:
        """Atualiza ou insere registros por (boundary_epoch, policy, gate_threshold)."""
        if not records:
            return
        existing = self.load_records()
        index: dict[tuple[int, str, int], int] = {
            (int(r["boundary_epoch"]), str(r["policy"]), int(r["gate_threshold"])): i for i, r in enumerate(existing)
        }
        for rec in records:
            payload = rec.to_dict()
            key = (rec.boundary_epoch, rec.policy, rec.gate_threshold)
            if key in index:
                existing[index[key]] = payload
            else:
                index[key] = len(existing)
                existing.append(payload)
        self._write_all(existing)

    def record_official_link(self, boundary_epoch: int, contract_id: int) -> None:
        """Associa contract_id oficial aos registros da fronteira correspondente."""
        existing = self.load_records()
        changed = False
        for row in existing:
            if int(row["boundary_epoch"]) == int(boundary_epoch):
                row["official_contract_id"] = int(contract_id)
                changed = True
        if changed:
            self._write_all(existing)

    def _write_all(self, rows: Sequence[dict[str, Any]]) -> None:
        """Regrava arquivo JSONL de forma atomica via arquivo temporario."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        content = "\n".join(json.dumps(r, allow_nan=False, sort_keys=True) for r in rows)
        tmp.write_text((content + "\n") if content else "", encoding="utf-8")
        tmp.replace(self.path)
