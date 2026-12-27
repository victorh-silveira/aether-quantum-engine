"""Manifesto imutavel e rotulagem contratual com empate como terceira classe."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal


ContractLabel = Literal["CALL", "PUT", "EMPATE"]


def contract_label_from_ticks(entry_tick: float, exit_tick: float) -> ContractLabel:
    """Classifica o desfecho contratual real; empate perde nos dois lados."""
    if entry_tick <= 0.0 or exit_tick <= 0.0:
        raise ValueError("Ticks de entrada e saida devem ser positivos")
    if exit_tick > entry_tick:
        return "CALL"
    if exit_tick < entry_tick:
        return "PUT"
    return "EMPATE"


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Registro versionado e auditavel de um snapshot imutavel de pesquisa."""

    experiment_id: str
    symbol: str
    start_epoch_utc: int
    end_epoch_utc: int
    source: str
    schema_version: str
    code_commit: str
    config_hash: str
    feature_version: str
    rubric_version: str
    model_revision: str
    expected_boundaries: int
    observed_boundaries: int
    missing_boundaries: int
    file_hashes: tuple[tuple[str, str], ...]
    duplicate_boundaries: int = 0
    ineligible_boundaries: int = 0
    artifact_version: str = ""
    table_row_counts: tuple[tuple[str, int], ...] = ()
    tie_rule: str = "tie_loses_both_sides"
    digest: str = ""

    @property
    def coverage_ratio(self) -> float:
        """Retorna fracao de fronteiras observadas sobre as esperadas."""
        if self.expected_boundaries <= 0:
            return 0.0
        return self.observed_boundaries / self.expected_boundaries

    def canonical_payload(self) -> dict[str, object]:
        """Serializa o manifesto sem o campo digest para verificacao criptografica."""
        raw = asdict(self)
        raw.pop("digest", None)
        raw["file_hashes"] = [list(pair) for pair in self.file_hashes]
        raw["table_row_counts"] = [list(pair) for pair in self.table_row_counts]
        return raw


def compute_manifest_digest(manifest: DatasetManifest) -> str:
    """Calcula hash SHA-256 deterministico sobre o conteudo canonico do manifesto."""
    serialized = json.dumps(manifest.canonical_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(serialized.encode("utf-8")).hexdigest()


def build_dataset_manifest(
    *,
    experiment_id: str,
    symbol: str,
    start_epoch_utc: int,
    end_epoch_utc: int,
    source: str,
    schema_version: str,
    code_commit: str,
    config_hash: str,
    feature_version: str,
    rubric_version: str,
    model_revision: str,
    expected_boundaries: int,
    observed_boundaries: int,
    file_hashes: dict[str, str],
    duplicate_boundaries: int = 0,
    ineligible_boundaries: int = 0,
    artifact_version: str = "",
    table_row_counts: dict[str, int] | None = None,
) -> DatasetManifest:
    """Constroi manifesto imutavel com invariantes de tempo, cobertura e digest SHA-256."""
    if not experiment_id.strip():
        raise ValueError("experiment_id obrigatorio")
    if end_epoch_utc <= start_epoch_utc:
        raise ValueError("end_epoch_utc deve ser maior que start_epoch_utc")
    if (
        expected_boundaries < 0
        or observed_boundaries < 0
        or observed_boundaries > expected_boundaries
        or duplicate_boundaries < 0
        or ineligible_boundaries < 0
    ):
        raise ValueError("Contagem de fronteiras invalida")
    sorted_hashes = tuple(sorted((str(k), str(v)) for k, v in file_hashes.items()))
    sorted_counts = tuple(sorted((str(k), int(v)) for k, v in (table_row_counts or {}).items()))
    base = DatasetManifest(
        experiment_id=experiment_id.strip(),
        symbol=symbol.strip(),
        start_epoch_utc=start_epoch_utc,
        end_epoch_utc=end_epoch_utc,
        source=source.strip(),
        schema_version=schema_version.strip(),
        code_commit=code_commit.strip(),
        config_hash=config_hash.strip(),
        feature_version=feature_version.strip(),
        rubric_version=rubric_version.strip(),
        model_revision=model_revision.strip(),
        expected_boundaries=expected_boundaries,
        observed_boundaries=observed_boundaries,
        missing_boundaries=expected_boundaries - observed_boundaries,
        file_hashes=sorted_hashes,
        duplicate_boundaries=duplicate_boundaries,
        ineligible_boundaries=ineligible_boundaries,
        artifact_version=artifact_version.strip(),
        table_row_counts=sorted_counts,
    )
    digest = compute_manifest_digest(base)
    return DatasetManifest(**{**asdict(base), "digest": digest})


def verify_manifest_integrity(manifest: DatasetManifest) -> bool:
    """Confere se o digest gravado corresponde exatamente aos campos atuais."""
    return bool(manifest.digest) and manifest.digest == compute_manifest_digest(manifest)


def verify_snapshot_files(manifest: DatasetManifest, root_dir: Path) -> bool:
    """Verifica digest do manifesto e hashes SHA-256 de todos os arquivos Parquet no disco."""
    if not verify_manifest_integrity(manifest):
        return False
    for rel_path, expected_hash in manifest.file_hashes:
        target = root_dir / rel_path
        if not target.is_file():
            return False
        if sha256(target.read_bytes()).hexdigest() != expected_hash:
            return False
    return True
