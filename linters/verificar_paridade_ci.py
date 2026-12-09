"""Confere os gates do Makefile, dos jobs do CI e da publicação."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def comandos(steps: list[dict]) -> list[str]:
    """Lê comandos diretos e os das actions compostas do repositório."""
    linhas = []
    for step in steps:
        linhas.extend(step.get("run", "").splitlines())
        action = step.get("uses", "")
        if action.startswith("./"):
            arquivo = ROOT / action / "action.yml"
            dados = yaml.safe_load(arquivo.read_text(encoding="utf-8"))
            linhas.extend(comandos(dados["runs"].get("steps", [])))
    return linhas


def verificar_python(makefile: str) -> None:
    """Confere a configuração comum dos gates Python."""
    declaracoes = dict(
        re.findall(r"(?m)^(QUALITY_PYTHON_PIN|QUALITY_PYPROJECT) := (.+)$", makefile)
    )
    versao = (
        (ROOT / declaracoes["QUALITY_PYTHON_PIN"]).read_text(encoding="utf-8").strip()
    )
    with (ROOT / declaracoes["QUALITY_PYPROJECT"]).open("rb") as arquivo:
        config = tomllib.load(arquivo)
    ferramentas = config["tool"]
    if config["project"]["requires-python"] != f"=={versao}":
        raise SystemExit("requires-python deve corresponder ao pin da versão")
    partes = versao.split(".")
    if ferramentas["ruff"]["target-version"] != f"py{partes[0]}{partes[1]}":
        raise SystemExit("Ruff deve usar a mesma série do Python do projeto")
    if "--strict-markers" not in ferramentas["pytest"]["ini_options"]["addopts"]:
        raise SystemExit("Pytest deve rejeitar marcadores não registrados")
    if ferramentas["coverage"]["report"]["fail_under"] != 100:
        raise SystemExit("O limite obrigatório da cobertura Python é 100%")


def main() -> None:
    """Exige correspondência entre os alvos locais e os jobs que liberam a entrega."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    verificar_python(makefile)
    linha = next(
        linha for linha in makefile.splitlines() if linha.startswith("ci-local:")
    )
    locais = set(linha.split()[1:])
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    )
    jobs = workflow["jobs"]
    obrigatorios = {
        f"ci-{job}" for job in jobs["release"]["needs"] if not job.startswith("deploy-")
    }
    if locais != obrigatorios:
        raise SystemExit(
            f"Gates divergentes entre ci-local e release: {sorted(locais ^ obrigatorios)}"
        )
    qualidade = next(
        linha for linha in makefile.splitlines() if linha.startswith("ci-quality:")
    )
    esperados = locais - {"ci-commitlint"}
    if set(qualidade.split()[1:]) != esperados:
        raise SystemExit("ci-quality deve cobrir os mesmos gates técnicos de ci-local")
    for arquivo in (
        ROOT / ".pre-commit-config.yaml",
        ROOT / "linters/pre-commit-config.yaml",
    ):
        if arquivo.is_file():
            config = yaml.safe_load(arquivo.read_text(encoding="utf-8"))
            hooks = [hook for repo in config["repos"] for hook in repo["hooks"]]
            if not any(
                hook.get("entry") == "make ci-quality"
                and hook.get("always_run")
                and hook.get("stages") == ["pre-commit"]
                for hook in hooks
            ):
                raise SystemExit(f"Hook de qualidade ausente em {arquivo.name}")
    for alvo in sorted(locais):
        job = jobs[alvo.removeprefix("ci-")]
        if job.get("continue-on-error") or job.get("if"):
            raise SystemExit(f"Gate condicional ou tolerante a falha: {alvo}")
        for step in job["steps"]:
            if any(re.match(rf"^make {alvo}(?: |$)", cmd) for cmd in comandos([step])):
                if step.get("if") or step.get("continue-on-error"):
                    raise SystemExit(f"Etapa obrigatória pode ser ignorada: {alvo}")
                break
        else:
            raise SystemExit(f"O job precisa chamar make {alvo}")


if __name__ == "__main__":
    main()
