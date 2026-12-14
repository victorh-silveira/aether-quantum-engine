"""Confere os gates do Makefile, pre-commit, CI/CD, cobertura 100% e Dependabot."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def comandos(steps: list[dict]) -> list[str]:
    """Lê comandos diretos e os das actions compostas do repositório."""
    linhas: list[str] = []
    for step in steps:
        linhas.extend(step.get("run", "").splitlines())
        action = step.get("uses", "")
        if action.startswith("./"):
            arquivo = ROOT / action / "action.yml"
            if arquivo.is_file():
                dados = yaml.safe_load(arquivo.read_text(encoding="utf-8"))
                linhas.extend(comandos(dados["runs"].get("steps", [])))
    return linhas


def verificar_python(makefile: str) -> None:
    """Confere a configuração comum dos gates Python."""
    padrao = r"(?m)^(QUALITY_PYTHON_PIN|QUALITY_PYPROJECT) := (.+)$"
    declaracoes = dict(re.findall(padrao, makefile))
    versao = (ROOT / declaracoes["QUALITY_PYTHON_PIN"]).read_text(encoding="utf-8").strip()
    pyproject_path = ROOT / declaracoes["QUALITY_PYPROJECT"]
    with pyproject_path.open("rb") as arquivo:
        config = tomllib.load(arquivo)
    ferramentas = config["tool"]
    if config["project"]["requires-python"] != f"=={versao}":
        raise SystemExit("requires-python deve corresponder ao pin da versão")
    partes = versao.split(".")
    if ferramentas["ruff"]["target-version"] != f"py{partes[0]}{partes[1]}":
        raise SystemExit("Ruff deve usar a mesma série do Python do projeto")
    if "--strict-markers" not in ferramentas["pytest"]["ini_options"]["addopts"]:
        raise SystemExit("Pytest deve rejeitar marcadores não registrados")
    if not ferramentas["coverage"]["run"].get("branch"):
        raise SystemExit("Coverage Python deve medir branches (branch = true)")
    if ferramentas["coverage"]["report"]["fail_under"] != 100:
        raise SystemExit("O limite obrigatório da cobertura Python é 100%")
    if ferramentas["interrogate"]["fail-under"] != 100:
        raise SystemExit("O limite obrigatório de docstrings (Interrogate) é 100%")


def _verificar_makefile_quality() -> None:
    quality_mk = (ROOT / "linters" / "quality.mk").read_text(encoding="utf-8")
    for token in ("AREA ?= all", "app-gate:", "app-ci:"):
        if token not in quality_mk:
            raise SystemExit(f"Contrato ausente em linters/quality.mk: {token}")


def _verificar_pre_commit() -> None:
    for arquivo in (
        ROOT / ".pre-commit-config.yaml",
        ROOT / "linters/pre-commit-config.yaml",
    ):
        if not arquivo.is_file():
            continue
        config = yaml.safe_load(arquivo.read_text(encoding="utf-8"))
        if not config.get("fail_fast"):
            raise SystemExit(f"fail_fast deve ser true em {arquivo.name}")
        hooks = [hook for repo in config["repos"] for hook in repo["hooks"]]
        obrigatorios = {
            "gitleaks-staged": ["pre-commit"],
            "app-gate-lint": ["pre-commit"],
            "app-gate-validate": ["pre-commit"],
            "commitlint": ["commit-msg"],
            "app-gate-security": ["pre-push"],
            "app-gate-test": ["pre-push"],
            "app-gate-build": ["pre-push"],
        }
        por_id = {h.get("id"): h for h in hooks}
        for hook_id, stages in obrigatorios.items():
            hook = por_id.get(hook_id)
            if not hook or hook.get("stages") != stages:
                msg = f"Hook obrigatório inválido ({hook_id}) em {arquivo.name}"
                raise SystemExit(msg)


def _verificar_workflow(makefile: str) -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    if "provenance" not in jobs:
        raise SystemExit("Job 'provenance' obrigatório no workflow")
    if "release" not in jobs:
        raise SystemExit("Job 'release' obrigatório no workflow")
    release_needs = jobs["release"].get("needs", [])
    if isinstance(release_needs, str):
        release_needs = [release_needs]
    if "provenance" not in release_needs:
        raise SystemExit("Job 'release' deve depender diretamente de 'provenance'")
    release_if = str(jobs["release"].get("if", ""))
    if "[skip-cd]" not in release_if:
        raise SystemExit("Job 'release' deve respeitar o marcador [skip-cd]")

    prov_needs = set(jobs["provenance"].get("needs", []))
    for job_id in prov_needs:
        if job_id == "commitlint":
            continue
        job = jobs[job_id]
        if job.get("continue-on-error") or job.get("if"):
            raise SystemExit(f"Gate condicional ou tolerante a falha: {job_id}")
        needs = job.get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        if "commitlint" not in needs:
            raise SystemExit(f"Job '{job_id}' deve depender de 'commitlint'")

    linha = next(ln for ln in makefile.splitlines() if ln.startswith("ci-local:"))
    locais = set(linha.split()[1:])
    qualidade = next(ln for ln in makefile.splitlines() if ln.startswith("ci-quality:"))
    if set(qualidade.split()[1:]) != (locais - {"ci-commitlint"}):
        raise SystemExit("ci-quality deve cobrir os mesmos gates técnicos de ci-local")


def main() -> None:
    """Exige correspondência entre Makefile, pre-commit, CI/CD e Dependabot."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    verificar_python(makefile)
    _verificar_makefile_quality()
    _verificar_pre_commit()
    _verificar_workflow(makefile)
    if not (ROOT / ".github" / "dependabot.yml").is_file():
        raise SystemExit(".github/dependabot.yml obrigatório não encontrado")
    if not (ROOT / "linters" / "licenses-allowlist.json").is_file():
        raise SystemExit("linters/licenses-allowlist.json obrigatório não encontrado")


if __name__ == "__main__":
    main()
