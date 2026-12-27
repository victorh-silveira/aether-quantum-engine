"""Contratos Make do fluxo Laya sem iniciar treino ou enviar ordens."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "target,expected",
    [
        ("app-cuda-check", "laya_cuda_check --mode laya"),
        ("app-run", "run.py"),
    ],
)
def test_make_routes_commands_and_preserves_paths_with_spaces(target, expected):
    root = Path(__file__).resolve().parents[3]
    args = [
        "make",
        "--no-print-directory",
        "--dry-run",
        target,
        "LAYA_SETTINGS=config/meu settings.json",
    ]
    if os.name == "nt":
        wsl_root = "/mnt/" + root.drive[0].lower() + root.as_posix()[2:]
        command = ["wsl.exe", "bash", "-lc", f"cd {shlex.quote(wsl_root)} && {shlex.join(args)}"]
    else:
        command = args
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True, timeout=30)
    assert expected in result.stdout
    if target == "app-cuda-check":
        assert '--settings "config/meu settings.json"' in result.stdout
    if target == "app-run":
        cuda_idx = result.stdout.index("laya_cuda_check --mode runtime")
        infra_idx = result.stdout.index("tools.kill_switch status")
        run_idx = result.stdout.index(expected)
        assert cuda_idx < infra_idx < run_idx
