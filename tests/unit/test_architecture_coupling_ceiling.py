"""Testes de guarda arquitetural: pureza do dominio, segredos e teto de acoplamento."""

from __future__ import annotations

import pathlib
import re

from src.shared.paths import repo_path


def _count(files: list[pathlib.Path], pattern: str) -> int:
    """Conta ocorrencias de regex em uma lista de arquivos Python."""
    return sum(len(re.findall(pattern, f.read_text(encoding="utf-8"))) for f in files)


def test_domain_purity_and_no_embedded_secrets() -> None:
    """Dominio nao importa infra/app/pandas e settings.json nao contem credenciais."""
    domain_files = list(repo_path("src", "domain").rglob("*.py"))
    forbidden = ("src.infrastructure", "src.application", "import pandas", "from pandas")
    for path in domain_files:
        text = path.read_text(encoding="utf-8")
        for marker in forbidden:
            assert marker not in text, f"{path} contem import proibido: {marker}"

    settings_text = repo_path("config", "settings.json").read_text(encoding="utf-8")
    assert not re.search(r"://[^:/@\s]+:[^/@\s]+@", settings_text)


def test_coupling_metrics_do_not_worsen_beyond_baseline() -> None:
    """Impede aumento de orch: Any, getattr(orch), vars(orch) e imports de infra na aplicacao."""
    app_files = list(repo_path("src", "application").rglob("*.py"))
    orch_files = list(repo_path("src", "application", "services", "orchestrator").glob("*.py"))
    assert len(orch_files) <= 60
    assert _count(app_files, r"orch:\s*Any") <= 177
    assert _count(app_files, r"getattr\(orch,") <= 215
    assert _count(app_files, r"vars\(orch\)") <= 46
    assert _count(app_files, r"from src\.infrastructure\.|import src\.infrastructure\.") <= 44
