"""Guarda AST contra novos limiares hardcoded de classificacao fora da rubrica."""

from __future__ import annotations

import ast

from src.shared.paths import repo_path


_ALLOWED_COMPARISON_NUMBERS = {0}


def test_laya_narrative_has_no_hardcoded_classification_thresholds() -> None:
    """Garante que toda classificacao numerica na narrativa vem de RubricConfig."""
    source = repo_path("src", "infrastructure", "inference", "laya_narrative.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    violations: list[tuple[int, float]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for part in (node.left, *node.comparators):
                if (
                    isinstance(part, ast.UnaryOp)
                    and isinstance(part.op, ast.USub)
                    and isinstance(part.operand, ast.Constant)
                ):
                    val = -float(part.operand.value)  # type: ignore[arg-type]
                    if val not in _ALLOWED_COMPARISON_NUMBERS:
                        violations.append((node.lineno, val))
                elif (
                    isinstance(part, ast.Constant)
                    and isinstance(part.value, (int, float))
                    and not isinstance(part.value, bool)
                ):
                    val = float(part.value)
                    if val not in _ALLOWED_COMPARISON_NUMBERS:
                        violations.append((node.lineno, val))
    assert violations == [], f"Limiares hardcoded encontrados em laya_narrative.py: {violations}"
