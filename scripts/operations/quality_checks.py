"""Validadores do contrato CI/CD para Python, Scripts e GitHub em aether-quantum-engine."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
_PKG_NAME_RE = re.compile(r"^([A-Za-z0-9_.-]+)")


def fail(message: str) -> None:
    """Exibe erro e encerra com codigo 1."""
    print(message, file=sys.stderr)
    raise SystemExit(1)


def check_radon(src_root: Path = SRC_ROOT, max_cc: int = 110, min_mi: float = 10.0) -> None:
    """Valida complexidade ciclomática e índice de manutenibilidade com Radon."""
    print(f"\n>>> Executando: Radon (CC <= {max_cc}, MI >= {min_mi})")
    cc_proc = subprocess.run(
        [sys.executable, "-m", "radon", "cc", "-s", "-j", str(src_root)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if cc_proc.returncode != 0:
        fail(f"[ERRO] Falha ao executar radon cc: {cc_proc.stderr.strip()}")
    violations: list[str] = []
    for file_path, blocks in json.loads(cc_proc.stdout or "{}").items():
        if isinstance(blocks, list):
            for block in blocks:
                cc_val = int(block.get("complexity", 0))
                if cc_val > max_cc:
                    violations.append(f"{file_path}:{block.get('lineno')} {block.get('name')} (CC={cc_val})")
    mi_proc = subprocess.run(
        [sys.executable, "-m", "radon", "mi", "-s", "-j", str(src_root)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if mi_proc.returncode != 0:
        fail(f"[ERRO] Falha ao executar radon mi: {mi_proc.stderr.strip()}")
    for file_path, info in json.loads(mi_proc.stdout or "{}").items():
        if isinstance(info, dict) and float(info.get("mi", 100.0)) < min_mi:
            violations.append(f"{file_path}: MI={info.get('mi')}")
    if violations:
        fail("[ERRO] Violacao Radon:\n  - " + "\n  - ".join(violations))
    print("[OK] Radon CC e MI dentro dos limites configurados.")


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_requirements_names(requirements_path: Path) -> set[str]:
    names: set[str] = set()
    if not requirements_path.is_file():
        return names
    for raw_line in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith(("-", "--")):
            continue
        match = _PKG_NAME_RE.match(line)
        if match:
            names.add(_normalize_pkg_name(match.group(1)))
    return names


def _extract_license(dist: importlib_metadata.Distribution) -> str:
    expr = dist.metadata.get("License-Expression")
    if expr and expr.strip():
        return expr.strip()
    lic = dist.metadata.get("License")
    if lic and lic.strip() and lic.strip().upper() != "UNKNOWN":
        return lic.strip().splitlines()[0][:100]
    classifiers = dist.metadata.get_all("Classifier") or []
    license_classifiers = [c.split(" :: ")[-1].strip() for c in classifiers if c.startswith("License :: ")]
    if license_classifiers:
        return " / ".join(sorted(set(license_classifiers)))
    return "UNKNOWN"


def check_runtime_licenses(
    requirements_path: Path | None = None,
    allowlist_path: Path | None = None,
) -> None:
    """Bloqueia licenças novas ou desconhecidas nas dependências runtime."""
    req_file = requirements_path or (REPO_ROOT / "requirements.txt")
    allow_file = allowlist_path or (REPO_ROOT / "linters" / "licenses-allowlist.json")
    print("\n>>> Executando: Auditoria de Licencas Runtime")
    if not allow_file.is_file():
        fail(f"[ERRO] Inventario de licencas ausente: {allow_file}")
    allow_data = json.loads(allow_file.read_text(encoding="utf-8"))
    allowed_licenses = set(allow_data.get("allowed_licenses", []))
    package_overrides: dict[str, str] = allow_data.get("package_overrides", {})

    dists = {
        _normalize_pkg_name(d.metadata["Name"]): d for d in importlib_metadata.distributions() if d.metadata["Name"]
    }
    visited: set[str] = set()
    queue = sorted(_parse_requirements_names(req_file))
    while queue:
        pkg = queue.pop(0)
        if pkg in visited or pkg not in dists:
            continue
        visited.add(pkg)
        for req_str in dists[pkg].requires or []:
            if ";" in req_str and "extra ==" in req_str:
                continue
            match = _PKG_NAME_RE.match(req_str.strip())
            if match:
                dep = _normalize_pkg_name(match.group(1))
                if dep not in visited:
                    queue.append(dep)

    violations: list[str] = []
    for pkg in sorted(visited):
        lic = package_overrides.get(pkg) or _extract_license(dists[pkg])
        if lic == "UNKNOWN" or lic not in allowed_licenses:
            violations.append(f"{pkg}: licenca nao homologada '{lic}'")
    if violations:
        fail("[ERRO] Licencas nao homologadas:\n  - " + "\n  - ".join(violations))
    print(f"[OK] {len(visited)} pacotes runtime verificados contra {allow_file.name}.")


def _changed_executable_lines(repo_root: Path) -> dict[str, set[int]]:
    git_bin = shutil.which("git")
    if git_bin is None:
        return {}
    diff_ranges: list[list[str]] = [[git_bin, "diff", "-U0", "HEAD", "--", "*.py"]]
    base_ref = os.environ.get("GITHUB_BASE_REF", "").strip()
    if base_ref:
        diff_ranges.append([git_bin, "diff", "-U0", f"origin/{base_ref}...HEAD", "--", "*.py"])
    else:
        has_parent = subprocess.run(
            [git_bin, "rev-parse", "--verify", "HEAD~1"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if has_parent.returncode == 0:
            diff_ranges.append([git_bin, "diff", "-U0", "HEAD~1..HEAD", "--", "*.py"])
    stdout_text = ""
    for cmd in diff_ranges:
        diff = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
        if diff.returncode == 0 and diff.stdout.strip():
            stdout_text = diff.stdout
            break
    if not stdout_text:
        return {}
    changed: dict[str, set[int]] = {}
    current_file: str | None = None
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
    for line in stdout_text.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:]
        elif line.startswith("@@ ") and current_file:
            match = hunk_re.match(line)
            if match:
                start = int(match.group(1))
                count = int(match.group(2) or "1")
                if count > 0:
                    changed.setdefault(current_file, set()).update(range(start, start + count))
    return changed


def verify_coverage_json(json_path: Path, started_at: float, repo_root: Path = REPO_ROOT) -> None:
    """Exige 100% statements global, 100% linhas+desvios em src/domain/ e 100% no diff."""
    if not json_path.is_file() or json_path.stat().st_size == 0:
        fail(f"[ERRO] Relatorio de cobertura ausente ou vazio: {json_path}")
    if json_path.stat().st_mtime + 1.0 < started_at:
        fail(f"[ERRO] Relatorio desatualizado (outro run): {json_path}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    totals = data.get("totals", {})
    lines_valid = int(totals.get("num_statements", 0))
    lines_covered = int(totals.get("covered_lines", 0))
    branches_valid = int(totals.get("num_branches", 0))
    branches_covered = int(totals.get("covered_branches", 0))
    if lines_valid <= 0 or lines_covered != lines_valid:
        fail(f"[ERRO] Cobertura de linhas abaixo de 100% exato: {lines_covered}/{lines_valid}")
    print(
        f"[INFO] Cobertura global informativa de desvios: {branches_covered}/{branches_valid} "
        f"(linhas={lines_covered}/{lines_valid})."
    )

    files_data = data.get("files", {})
    domain_failures: list[str] = []
    for cov_file, info in files_data.items():
        norm = cov_file.replace("\\", "/")
        if norm.startswith("src/domain/") or "/src/domain/" in norm:
            summary = info.get("summary", {})
            d_lc = int(summary.get("covered_lines", 0))
            d_lv = int(summary.get("num_statements", 0))
            d_bc = int(summary.get("covered_branches", 0))
            d_bv = int(summary.get("num_branches", 0))
            if d_lc != d_lv or d_bc != d_bv:
                domain_failures.append(f"{norm}: linhas={d_lc}/{d_lv}, desvios={d_bc}/{d_bv}")
    if domain_failures:
        fail("[ERRO] Dominio abaixo de 100% linhas/desvios:\n  - " + "\n  - ".join(domain_failures))

    changed_map = _changed_executable_lines(repo_root)
    if changed_map:
        uncovered_diff: list[str] = []
        for rel_file, changed_lines in changed_map.items():
            for cov_file, info in files_data.items():
                norm = cov_file.replace("\\", "/")
                if rel_file.endswith(norm) or norm.endswith(rel_file):
                    missing = set(info.get("missing_lines", []))
                    for ln in sorted(changed_lines):
                        if ln in missing:
                            uncovered_diff.append(f"{rel_file}:{ln}")
        if uncovered_diff:
            fail("[ERRO] Linhas executaveis alteradas sem cobertura:\n  - " + "\n  - ".join(uncovered_diff))
    print("[OK] Cobertura 100% (global statements + domain linhas/desvios + diff) confirmada.")


def run_mutmut_gate(repo_root: Path = REPO_ROOT) -> None:
    """Executa Mutmut 2.5.1 no escopo de domínio e exige 0 sobreviventes."""
    cache_file = repo_root / ".mutmut-cache"
    if cache_file.exists():
        cache_file.unlink()
    env = os.environ.copy()
    py_bin = str(Path(sys.executable).parent)
    env["PATH"] = f"{py_bin}{os.pathsep}{env.get('PATH', '')}"
    targets = ("src/domain/services/laya_bollinger_policy.py",)
    for target in targets:
        if cache_file.exists():
            cache_file.unlink()
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mutmut",
                "run",
                f"--paths-to-mutate={target}",
                f"--runner={sys.executable} -m pytest -x --assert=plain --no-cov tests/unit/domain/test_laya_bollinger_policy.py",
                "--CI",
            ],
            cwd=repo_root,
            env=env,
            check=False,
        )
        res = subprocess.run(
            [sys.executable, "-m", "mutmut", "results"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if cache_file.exists():
            cache_file.unlink()
        out = res.stdout or ""
        if proc.returncode != 0 or any(tag in out for tag in ("Survived", "Timed out", "Suspicious", "Skipped")):
            fail(f"[ERRO] Mutmut abaixo de 100% em {target}:\n{out}")
    print("[OK] Mutacao 100% no dominio confirmada (0 sobreviventes).")


def current_time() -> float:
    """Retorna o timestamp atual em segundos."""
    return time.time()
