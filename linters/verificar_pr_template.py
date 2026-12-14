"""Valida o preenchimento do template de PR em PT-BR no GitHub Actions."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"


def _required_headings(template_text: str) -> list[str]:
    return [line.strip() for line in template_text.splitlines() if line.strip().startswith("## ")]


def main() -> None:
    """Confere se o corpo do PR possui as seções obrigatórias do template em PT-BR."""
    event_path = os.environ.get("GITHUB_EVENT_PATH", "").strip()
    pr_author = ""
    if event_path and Path(event_path).is_file():
        payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
        pr_author = str(payload.get("pull_request", {}).get("user", {}).get("login", "")).strip().lower()
    actor = os.environ.get("GITHUB_ACTOR", "").strip().lower()
    if pr_author == "dependabot[bot]" or actor == "dependabot[bot]":
        sys.stdout.write("[OK] PR do Dependabot: corpo gerado pelo GitHub (template PT-BR dispensado).\n")
        return
    body = os.environ.get("PR_BODY", "").strip()
    if not body:
        raise SystemExit("Corpo do PR vazio: preencha .github/PULL_REQUEST_TEMPLATE.md.")
    if not TEMPLATE_PATH.is_file():
        raise SystemExit(f"Template de PR ausente: {TEMPLATE_PATH}")
    headings = _required_headings(TEMPLATE_PATH.read_text(encoding="utf-8"))
    missing = [h for h in headings if h not in body]
    if missing:
        raise SystemExit(f"Secoes obrigatorias ausentes no corpo do PR: {missing}")
    cleaned = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL).strip()
    if len(cleaned) < 20:
        raise SystemExit("Corpo do PR insuficiente apos remover comentarios HTML.")
    sys.stdout.write("[OK] Template de PR em PT-BR validado com sucesso.\n")


if __name__ == "__main__":
    main()
