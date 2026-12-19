from pathlib import Path

from scripts.operations import clean_workspace
from scripts.operations.clean_workspace import _repo_root_for_bash, build_safe_remove


def test_test_profile_limits_parallel_workers_on_windows(monkeypatch):
    monkeypatch.setattr(clean_workspace.sys, "platform", "win32")
    monkeypatch.setattr(clean_workspace, "_available_ram_gb", lambda: 64.0)
    assert clean_workspace.resolve_test_execution_profile().parallel_workers == 0


def test_test_profile_limits_parallel_workers_on_linux(monkeypatch):
    monkeypatch.setattr(clean_workspace.sys, "platform", "linux")
    monkeypatch.setattr(clean_workspace, "_available_ram_gb", lambda: 64.0)
    assert clean_workspace.resolve_test_execution_profile().parallel_workers <= 2


def test_stage_test_uses_bounded_streamed_process(monkeypatch):
    calls = []
    monkeypatch.setattr(
        clean_workspace,
        "resolve_test_execution_profile",
        lambda: clean_workspace.TestExecutionProfile("seguro", 0, 8.0),
    )
    monkeypatch.setattr(clean_workspace, "_purge_coverage_artifacts", lambda _root: None)
    monkeypatch.setattr(clean_workspace, "_release_parent_memory", lambda: None)
    monkeypatch.setattr(clean_workspace, "verify_coverage_json", lambda *_a, **_kw: None)
    monkeypatch.setattr(clean_workspace, "run_mutmut_gate", lambda *_a, **_kw: None)
    monkeypatch.setattr(clean_workspace.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    clean_workspace.stage_test()
    assert calls[0][0][0][calls[0][0][0].index("-n") + 1] == "0"
    assert calls[0][1]["timeout"] == 600
    assert "capture_output" not in calls[0][1]


def test_gitleaks_source_uses_linux_path_for_wsl_checkout():
    assert _repo_root_for_bash(Path("//wsl.localhost/kali-linux/home/victor/aether")) == "/home/victor/aether"


def test_build_safe_remove_skips_docker_bind_mounts(tmp_path: Path):
    meta_model = tmp_path / "infra" / "docker" / "meta-models" / "meta_lgbm.pkl"
    meta_model.parent.mkdir(parents=True)
    meta_model.write_bytes(b"pkl")
    cache = tmp_path / "app" / ".pytest_cache"
    cache.mkdir(parents=True)

    safe_remove, preserved = build_safe_remove(tmp_path)
    assert len(preserved) == 1

    safe_remove(meta_model)
    safe_remove(cache)

    assert meta_model.exists()
    assert not cache.exists()


def test_stage_clean_light_preserves_app_data(tmp_path: Path, monkeypatch):
    """Modo --light-clean deve preservar app/data e limpar apenas caches e logs."""
    app_dir = tmp_path / "app"
    data_file = app_dir / "data" / "dl" / "cache.parquet"
    data_file.parent.mkdir(parents=True)
    data_file.write_bytes(b"data")
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True)
    (logs_dir / "run.log").write_text("ok", encoding="utf-8")

    monkeypatch.setattr(clean_workspace, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(clean_workspace, "APP_ROOT", app_dir)
    clean_workspace.stage_clean(light=True)

    assert data_file.exists()
    assert not logs_dir.exists()


def test_limpeza_remove_caches_e_espelhos_sem_remover_config(tmp_path: Path):
    """Cobre caches novos, espelhos de sessão e arquivos de configuração."""
    transient = (
        ".cache/replay.json",
        ".hypothesis/examples",
        "src/__pycache__/model.pyc",
        "coverage.json",
        "data/state.json",
        "data/session_state.json",
    )
    for relative in (*transient, ".env", "config/settings.json", "data/deriv/historico.json"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    remove, _ = build_safe_remove(tmp_path)
    clean_workspace.clean_workspace_artifacts(tmp_path, tmp_path, remove, light=True)
    assert not any((tmp_path / relative).exists() for relative in transient)
    assert all(
        (tmp_path / relative).exists() for relative in (".env", "config/settings.json", "data/deriv/historico.json")
    )


def test_build_safe_remove_skips_git_internal_paths(tmp_path: Path):
    git_obj = tmp_path / ".git" / "objects" / "ab" / "cdef1234"
    git_obj.parent.mkdir(parents=True)
    git_obj.write_bytes(b"blob")

    safe_remove, _ = build_safe_remove(tmp_path)
    safe_remove(git_obj)
    safe_remove(tmp_path / ".git")

    assert git_obj.exists()
