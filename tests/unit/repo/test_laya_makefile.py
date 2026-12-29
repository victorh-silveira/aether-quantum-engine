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
        ("app-recon", "laya_recon"),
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


def test_makefile_unifica_recon_sem_app_edge_scan():
    """Garante que app-edge-scan foi removido e app-recon permanece unico."""
    makefile = (Path(__file__).resolve().parents[3] / "Makefile").read_text(encoding="utf-8")
    assert "app-edge-scan" not in makefile
    assert "app-recon:" in makefile


def test_makefile_define_alvos_forex_mix_top5():
    """Garante apenas app-binary e app-forex no Makefile sem aliases ou sintéticos no MT5."""
    makefile = (Path(__file__).resolve().parents[3] / "Makefile").read_text(encoding="utf-8")
    assert "app-binary:" in makefile
    assert "app-binary-paper:" in makefile
    assert "app-forex:" in makefile
    assert "app-forex-paper:" in makefile
    assert "app-forex-train:" in makefile
    assert "app-forex-recon:" in makefile
    assert "app-binary-kelly:" not in makefile
    assert "app-dual:" not in makefile
    assert "app-dual-paper:" not in makefile
    assert "app-binary-run:" not in makefile
    assert "app-mt5-run:" not in makefile
    assert "app-linear-run:" not in makefile
    assert "BINARY_BASE_PCT ?= 0.025" in makefile
    assert "BINARY_SIZING ?= paroli" in makefile
    assert "MT5_BASE_PROFIT_PCT ?= 0.025" in makefile
    assert "MT5_SYMBOLS ?= EURUSD,USDCHF,EURGBP,CADCHF,CHFJPY,USDJPY,GBPUSD" in makefile
    assert "MT5_RECOVERY ?= anti_martingale" in makefile
    assert "mt5_1hz25v" not in makefile
    assert "OTC_NDX,OTC_DJI,OTC_GDAXI,OTC_N225,OTC_FTSE" in makefile
