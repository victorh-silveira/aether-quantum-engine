"""Sincronia da matriz docs/agent-coverage.md com rules, skills e docs."""

from __future__ import annotations

import os
import re
from pathlib import Path

from src.shared.paths import repo_path


_RULE_RE = re.compile(r"`([a-z0-9_-]+\.mdc)`")
_SKILL_RE = re.compile(r"`([a-z0-9_-]+)`")
_GLOBAL_SKILLS_HEADING = "## Skills Globais e Economia de Tokens"
_GLOBAL_SKILLS_DIR = "AGENT_GLOBAL_SKILLS_DIR"
_DOC_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+\.md)\)")


def _declared_global_skills() -> set[str]:
    text = repo_path("AGENTS.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines.count(_GLOBAL_SKILLS_HEADING) == 1, "seção de skills globais ausente ou duplicada"
    global_skills: set[str] = set()
    for line in lines[lines.index(_GLOBAL_SKILLS_HEADING) + 1 :]:
        if line.startswith("## "):
            break
        if line.startswith("- "):
            global_skills.update(_SKILL_RE.findall(line))
    assert global_skills, "seção de skills globais sem nomes declarados"
    return global_skills


def _matrix_rows() -> list[str]:
    text = repo_path("docs", "agent-coverage.md").read_text(encoding="utf-8")
    rows: list[str] = []
    in_matrix = False
    for line in text.splitlines():
        if line.startswith("## Matriz"):
            in_matrix = True
            continue
        if in_matrix and line.startswith("## "):
            break
        if in_matrix and line.startswith("|") and "Superficie" not in line and not line.startswith("|---"):
            rows.append(line)
    return rows


def test_agent_instruction_files_match() -> None:
    assert repo_path("AGENTS.md").read_bytes() == repo_path("GEMINI.md").read_bytes()


def test_local_skills_directory_only_contains_readme() -> None:
    local_skills = repo_path(".agents", "skills")
    assert {entry.name for entry in local_skills.iterdir()} == {"README.md"}
    assert (local_skills / "README.md").is_file()


def test_declared_global_skills_exist_when_catalog_configured() -> None:
    catalog_path = os.environ.get(_GLOBAL_SKILLS_DIR)
    if catalog_path is None:
        return

    catalog = Path(catalog_path).expanduser()
    assert catalog_path.strip() and catalog.is_dir(), f"catálogo global inválido ({_GLOBAL_SKILLS_DIR}): {catalog}"
    missing = sorted(name for name in _declared_global_skills() if not (catalog / name / "SKILL.md").is_file())
    assert not missing, f"skills globais ausentes em {catalog}: {', '.join(missing)}"


def test_agent_coverage_matrix_rules_and_skills_exist() -> None:
    rows = _matrix_rows()
    assert len(rows) >= 10
    rules_dir = repo_path(".agents", "rules")
    global_skills = _declared_global_skills()
    for row in rows:
        cols = [c.strip() for c in row.strip("|").split("|")]
        assert len(cols) >= 4
        rule_cell, skill_cell = cols[2], cols[3]
        for name in _RULE_RE.findall(rule_cell):
            assert (rules_dir / name).is_file(), f"rule ausente: {name}"
        cell_skills = set(_SKILL_RE.findall(skill_cell))
        assert cell_skills, f"linha sem skill global: {cols[0]}"
        undeclared_skills = cell_skills - global_skills
        assert not undeclared_skills, f"skills globais não declaradas: {', '.join(sorted(undeclared_skills))}"


def test_agent_coverage_matrix_docs_exist() -> None:
    rows = _matrix_rows()
    docs_root = repo_path("docs")
    for row in rows:
        cols = [c.strip() for c in row.strip("|").split("|")]
        doc_cell = cols[1]
        for _label, rel in _DOC_LINK_RE.findall(doc_cell):
            path = (docs_root / rel).resolve()
            assert path.is_file(), f"doc ausente: {rel}"


def test_all_rules_are_always_apply() -> None:
    rules_dir = repo_path(".agents", "rules")
    files = sorted(rules_dir.glob("*.mdc"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "alwaysApply: true" in text, f"{path.name} sem alwaysApply: true"
        assert "alwaysApply: false" not in text, f"{path.name} ainda false"
