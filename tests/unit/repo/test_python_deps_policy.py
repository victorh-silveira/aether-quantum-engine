"""Politica anti-redundancia de requirements Python."""

from __future__ import annotations

import re
from pathlib import Path

from src.shared.paths import repo_path


_REQ_LINE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)")
_PANDAS_IMPORT = re.compile(r"^\s*(import\s+pandas\b|from\s+pandas\b)")
_EXTRA_DF = frozenset(
    {
        "modin",
        "dask",
        "cudf",
        "vaex",
        "datatable",
        "pyarrow-dataset",
        "pandas",
    }
)
_SCAN_ROOTS = ("src", "infra/docker", "run.py", "scripts")
_HOST_PIN_MARKERS = (
    "websockets==17.4",
    "httpx==0.28.1",
    "numpy==2.5.5",
    "torch==2.16.0",
)


def _package_names(path) -> set[str]:
    names: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _REQ_LINE.match(line)
        if not match:
            continue
        names.add(match.group(1).split("[", 1)[0].lower().replace("_", "-"))
    return names


def _requirement_files() -> list[Path]:
    return [
        repo_path("requirements.txt"),
        repo_path("requirements-dev.txt"),
        repo_path("requirements-cuda.txt"),
    ]


def test_requirements_dev_no_coverage_with_pytest_cov():
    names = _package_names(repo_path("requirements-dev.txt"))
    if "pytest-cov" in names:
        assert "coverage" not in names


def test_requirements_forbid_pandas_and_extra_dataframe_libs():
    for path in _requirement_files():
        names = _package_names(path)
        assert "pandas" not in names, f"{path}: pandas proibido"
        forbidden = names & (_EXTRA_DF - {"pandas"})
        assert not forbidden, f"{path}: libs DF extras {sorted(forbidden)}"
        if path.name == "requirements-research.txt":
            assert "polars" in names


def test_host_requirements_keep_senior_pins():
    text = repo_path("requirements.txt").read_text(encoding="utf-8")
    for marker in _HOST_PIN_MARKERS:
        assert marker in text, f"pin ausente: {marker}"
    research = repo_path("requirements-research.txt").read_text(encoding="utf-8")
    assert "polars==2.1.0" in research
    cuda = repo_path("requirements-cuda.txt").read_text(encoding="utf-8")
    assert "--index-url https://download.pytorch.org/whl/cu132" in cuda
    assert "torch==2.16.0+cu132" in cuda


def test_first_party_has_no_pandas_import():
    offenders: list[str] = []
    root = repo_path()
    for rel in _SCAN_ROOTS:
        base = root / rel
        if base.is_file():
            targets = [base]
        elif base.is_dir():
            targets = list(base.rglob("*.py"))
        else:
            continue
        for path in targets:
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                if _PANDAS_IMPORT.match(line):
                    offenders.append(str(path.relative_to(root)).replace("\\", "/"))
                    break
    assert not offenders, f"import pandas proibido: {offenders}"


def test_minio_model_store_offloads_sync_sdk():
    text = repo_path("src", "infrastructure", "storage", "minio_model_store.py").read_text(encoding="utf-8")
    assert "asyncio.to_thread" in text
