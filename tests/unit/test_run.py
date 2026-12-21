import asyncio
import json
import sys
from unittest.mock import AsyncMock, MagicMock, mock_open, patch

import pytest

import run
from src.application.services.orchestrator.engine_session import (
    create_authenticated_auth,
    load_engine_config,
)


_MIN_CONFIG = {
    "logging": {"log_file": "logs/test.log"},
    "trading": {"mode": "demo"},
    "orchestrator": {},
}


@pytest.mark.asyncio
async def test_shadow_m1_sobrescreve_apenas_o_processo():
    """A opção de leitura impede iniciar o perfil demo de compra."""
    config = {
        "trading": {"mode": "demo"},
        "laya": {"execution_mode": "demo_probe"},
        "data_handler": {"micro_granularity": 60},
    }
    with (
        patch("run.load_engine_config", return_value=(config, MagicMock())),
        patch("run.create_authenticated_auth", return_value=None) as auth,
    ):
        assert await run.main(shadow_m1=True) == 1
        assert auth.call_args.args[0]["laya"]["execution_mode"] == "shadow"
        assert config["laya"]["execution_mode"] == "demo_probe"
        config["trading"]["mode"] = "real"
        with pytest.raises(ValueError):
            await run.main(shadow_m1=True)
        auth.assert_called_once()


def test_emit_fatal_startup_error_skips_closed_stderr():
    stderr = MagicMock()
    stderr.closed = True
    with patch.object(sys, "stderr", stderr):
        run._emit_fatal_startup_error(RuntimeError("boom"))


def test_emit_fatal_startup_error_writes_to_stderr():
    stderr = MagicMock()
    stderr.closed = False
    with (
        patch.object(sys, "stderr", stderr),
        patch("builtins.print") as print_mock,
    ):
        run._emit_fatal_startup_error(RuntimeError("boom"))
    print_mock.assert_called_once()


def test_emit_fatal_startup_error_swallows_print_failure():
    with patch("builtins.print", side_effect=OSError("stream down")):
        run._emit_fatal_startup_error(RuntimeError("boom"))


def test_emit_fatal_startup_error_skips_missing_stderr():
    with patch.object(sys, "stderr", None):
        run._emit_fatal_startup_error(RuntimeError("boom"))


@pytest.mark.asyncio
async def test_main_returns_130_on_keyboard_interrupt():
    orch = MagicMock()
    orch.run = AsyncMock(side_effect=KeyboardInterrupt())
    orch.stop = AsyncMock()
    with (
        patch("run.load_engine_config", return_value=({}, MagicMock())),
        patch("run.create_authenticated_auth", return_value=MagicMock()),
        patch("run.Orchestrator", return_value=orch),
    ):
        assert await run.main() == 130
    orch.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_main_returns_130_on_cancelled_error():
    orch = MagicMock()
    orch.run = AsyncMock(side_effect=asyncio.CancelledError())
    orch.stop = AsyncMock()
    with (
        patch("run.load_engine_config", return_value=({}, MagicMock())),
        patch("run.create_authenticated_auth", return_value=MagicMock()),
        patch("run.Orchestrator", return_value=orch),
    ):
        assert await run.main() == 130


@pytest.mark.asyncio
async def test_main_returns_1_when_auth_missing():
    with (
        patch("run.load_engine_config", return_value=({}, MagicMock())),
        patch("run.create_authenticated_auth", return_value=None),
    ):
        assert await run.main() == 1


@pytest.mark.asyncio
async def test_main_returns_0_when_running_cleanly():
    orch = MagicMock()
    orch.run = AsyncMock()
    orch.stop = AsyncMock()
    orch.running = True
    with (
        patch("run.load_engine_config", return_value=({}, MagicMock())),
        patch("run.create_authenticated_auth", return_value=MagicMock()),
        patch("run.Orchestrator", return_value=orch),
    ):
        assert await run.main() == 0


@pytest.mark.asyncio
async def test_main_returns_1_when_loop_ends_before_running():
    orch = MagicMock()
    orch.run = AsyncMock()
    orch.stop = AsyncMock()
    orch.running = False
    with (
        patch("run.load_engine_config", return_value=({}, MagicMock())),
        patch("run.create_authenticated_auth", return_value=MagicMock()),
        patch("run.Orchestrator", return_value=orch),
    ):
        assert await run.main() == 1


@pytest.mark.asyncio
async def test_main_records_terminal_failure_as_critical():
    logger = MagicMock()
    orch = MagicMock(run=AsyncMock(side_effect=RuntimeError("private detail")), stop=AsyncMock())
    with (
        patch("run.load_engine_config", return_value=({}, logger)),
        patch("run.create_authenticated_auth", return_value=MagicMock()),
        patch("run.Orchestrator", return_value=orch),
    ):
        assert await run.main() == 1
    logger.critical.assert_called_once_with("Motor interrompido por erro inesperado (%s).", "RuntimeError")
    orch.stop.assert_awaited_once()


def test_load_engine_config_reads_settings():
    payload = json.dumps(_MIN_CONFIG)
    with (
        patch("src.application.services.orchestrator.engine_session.os.chdir"),
        patch(
            "src.application.services.orchestrator.engine_session.repo_path",
            return_value=MagicMock(open=mock_open(read_data=payload)),
        ),
        patch("src.application.services.orchestrator.engine_session.setup_logger", return_value=MagicMock()),
    ):
        config, logger = load_engine_config()
    assert config["trading"]["mode"] == "demo"
    assert logger is not None


def test_create_authenticated_auth_returns_none_without_pat():
    auth = MagicMock()
    auth.get_pat.return_value = ""
    with patch("src.application.services.orchestrator.engine_session.AuthManager", return_value=auth):
        assert create_authenticated_auth(_MIN_CONFIG, MagicMock()) is None


def test_create_authenticated_auth_returns_none_when_rest_client_fails():
    auth = MagicMock()
    auth.get_pat.return_value = "pat_token"
    auth.rest_client.side_effect = RuntimeError("rest down")
    with patch("src.application.services.orchestrator.engine_session.AuthManager", return_value=auth):
        assert create_authenticated_auth(_MIN_CONFIG, MagicMock()) is None


def test_create_authenticated_auth_returns_manager_when_pat_valid():
    auth = MagicMock()
    auth.get_pat.return_value = "pat_token"
    with patch("src.application.services.orchestrator.engine_session.AuthManager", return_value=auth):
        assert create_authenticated_auth(_MIN_CONFIG, MagicMock()) is auth


def test_engine_instance_lock_rejects_second_instance_and_allows_restart(tmp_path):
    """Impede dois motores simultâneos e libera a trava ao sair."""
    lock = tmp_path / "engine.lock"
    with (
        run.engine_instance_lock(lock),
        pytest.raises(RuntimeError, match="trava do motor"),
        run.engine_instance_lock(lock),
    ):
        pytest.fail("Segunda instância adquiriu a trava")
    with run.engine_instance_lock(lock):
        assert lock.is_file()


def test_load_engine_config_rejects_inversion_outside_demo():
    """Impede a inicialização com inversão num modo diferente de demo."""
    payload = json.dumps({"trading": {"mode": "live"}, "laya": {"invert_direction_demo": True}})
    with (
        patch("src.application.services.orchestrator.engine_session.os.chdir"),
        patch(
            "src.application.services.orchestrator.engine_session.repo_path",
            return_value=MagicMock(open=mock_open(read_data=payload)),
        ),
        pytest.raises(ValueError, match="trading.mode=demo"),
    ):
        load_engine_config()


@pytest.mark.parametrize(
    ("mode", "margin", "global_invert", "error"),
    [("live", 0.2, False, "trading.mode=demo"), ("demo", -1, False, "valor finito"), ("demo", 0.2, True, "apenas uma")],
)
def test_load_engine_config_guards_minority_experiment(mode, margin, global_invert, error):
    """Impede margem inválida, operação real e composição com inversão global."""
    payload = json.dumps(
        {"trading": {"mode": mode}, "laya": {"minority_margin_demo_pp": margin, "invert_direction_demo": global_invert}}
    )
    with (
        patch("src.application.services.orchestrator.engine_session.os.chdir"),
        patch(
            "src.application.services.orchestrator.engine_session.repo_path",
            return_value=MagicMock(open=mock_open(read_data=payload)),
        ),
        pytest.raises(ValueError, match=error),
    ):
        load_engine_config()


@pytest.mark.parametrize(
    ("mode", "bollinger", "global_invert", "error"),
    [
        ("live", 0.8612, False, "trading.mode=demo"),
        ("demo", "inf", False, "número finito"),
        ("demo", 0.8612, True, "apenas uma"),
    ],
)
def test_load_engine_config_guards_bollinger_experiment(mode, bollinger, global_invert, error):
    """Impede limiar inválido, modo real e combinação com outro experimento."""
    payload = json.dumps(
        {
            "trading": {"mode": mode},
            "laya": {"invert_direction_demo": global_invert, "minority_bollinger_demo_max": bollinger},
        }
    )
    with (
        patch("src.application.services.orchestrator.engine_session.os.chdir"),
        patch(
            "src.application.services.orchestrator.engine_session.repo_path",
            return_value=MagicMock(open=mock_open(read_data=payload)),
        ),
        pytest.raises(ValueError, match=error),
    ):
        load_engine_config()


@pytest.mark.asyncio
async def test_protege_encerramento_cli():
    """Preserva a limpeza do motor contra interrupções repetidas."""
    orch = MagicMock()
    orch.run = AsyncMock(side_effect=asyncio.CancelledError())
    orch.stop = AsyncMock()
    with (
        patch("run.load_engine_config", return_value=({}, MagicMock())),
        patch("run.create_authenticated_auth", return_value=MagicMock()),
        patch("run.Orchestrator", return_value=orch),
        patch("run.signal.signal") as protect,
    ):
        assert await run.main(cli=True) == 130
        protect.assert_called_once_with(run.signal.SIGINT, run.signal.SIG_IGN)
    orch.stop.assert_awaited_once()
