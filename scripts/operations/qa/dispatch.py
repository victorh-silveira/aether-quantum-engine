"""Despacho de area/estagio fora do Python."""

from pathlib import Path

from scripts.operations.qa.common import STAGES, require_tool, run_cmd
from scripts.operations.qa.docker import run_docker
from scripts.operations.qa.json_area import run_json
from scripts.operations.qa.rust import run_rust
from scripts.operations.qa.shell import run_shell
from scripts.operations.qa.yaml_area import run_yaml
import sys


def run_config_text(stage: str, root: Path, *, kind: str = "all") -> None:
    """Valida JSON de config e/ou YAML operacional dentro do job Python."""
    if kind not in {"all", "json", "yaml"}:
        raise ValueError(f"config-text desconhecido: {kind}")
    if kind in {"all", "json"}:
        run_json(stage, root)
    if kind in {"all", "yaml"}:
        run_yaml(stage, root)


def run_area_stage(area: str, stage: str, root: Path) -> None:
    """Roteia area nao-python para o modulo correspondente."""
    if stage not in STAGES:
        raise ValueError(f"estagio desconhecido: {stage}")
    if area == "docker":
        run_docker(stage, root)
        return
    if area in {"shell", "scripts"}:
        run_shell(stage, root)
        return
    if area in {"github", "workflows"}:
        if stage == "lint":
            actionlint = require_tool("actionlint", area="github")
            workflows = sorted((root / ".github" / "workflows").glob("*.y*ml"))
            if workflows:
                run_cmd(
                    [actionlint, *[str(w.relative_to(root)) for w in workflows]], cwd=root, description="Actionlint"
                )
        elif stage == "validate":
            run_cmd(
                [sys.executable, "-m", "pre_commit", "validate-config", ".pre-commit-config.yaml"],
                cwd=root,
                description="Pre-commit Validate",
            )
        return
    if area == "rust":
        run_rust(stage, root)
        return
    raise ValueError(f"area desconhecida: {area}")
