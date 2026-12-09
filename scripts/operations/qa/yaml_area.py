"""Gates YAML (compose, pre-commit, GitHub Actions)."""

from pathlib import Path


from scripts.operations.qa.common import skip


def _yaml_files(root: Path) -> list[Path]:
    candidates = [
        root / "infra" / "docker" / "docker-compose.yml",
        root / ".pre-commit-config.yaml",
    ]
    github = root / ".github"
    if github.is_dir():
        candidates.extend(sorted(github.rglob("*.yml")))
        candidates.extend(sorted(github.rglob("*.yaml")))
    return [path for path in candidates if path.is_file()]


def _assert_yaml_text(path: Path) -> None:
    import yaml  # noqa: PLC0415 - apenas os gates de YAML precisam de PyYAML

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"{path} vazio")
    for line in text.splitlines():
        if line.startswith("\t"):
            raise ValueError(f"{path} usa tab na indentacao")
    try:
        for _ in yaml.safe_load_all(text):
            pass
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML inválido em {path}: {exc}") from exc


def run_yaml(stage: str, root: Path) -> None:
    """Executa um estagio de validacao YAML operacional."""
    files = _yaml_files(root)
    if not files:
        skip("python", "nenhum YAML")
        return
    if stage in {"lint", "validate", "test"}:
        for path in files:
            _assert_yaml_text(path)
            print(f"[python] yaml {stage} ok {path.relative_to(root)}")
        return
    skip("python", f"yaml estagio {stage} coberto por gitleaks")
