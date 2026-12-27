"""Ponto de entrada: carrega configuracao e executa o orquestrador."""

import argparse
import asyncio
import hashlib
import logging
import os
import signal
import sys
import tempfile
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.application.composition_root import compose_runtime_adapters
from src.application.services.orchestrator import Orchestrator
from src.application.services.orchestrator.engine_session import (
    create_authenticated_auth,
    load_engine_config,
)
from src.application.services.polars_runtime import ensure_polars_max_threads
from src.domain.models.typed_settings import parse_typed_settings
from src.shared.asyncio_runner import run_async, silence_asyncio_debug
from src.shared.paths import REPO_ROOT


if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


_SHUTDOWN_EXC_MARKERS = (
    "Event loop is closed",
    "CancelledError",
    "NoneType object",
    "cannot schedule new futures",
    "call_exception_handler",
)

_original_excepthook = sys.excepthook


def engine_instance_lock_path() -> Path:
    """Identifica a trava do checkout no diretório temporário do sistema."""
    workspace = os.path.normcase(str(REPO_ROOT.resolve()))
    identity = hashlib.sha256(workspace.encode()).hexdigest()
    return Path(tempfile.gettempdir()) / f"aether-engine-{identity}.lock"


def _interpreter_finalizing() -> bool:
    """Indica se o interpretador Python esta no estagio final de encerramento."""
    if sys is None:
        return True
    is_finalizing = getattr(sys, "is_finalizing", None)
    if callable(is_finalizing):
        return bool(is_finalizing())
    return False


def _logging_module_unavailable() -> bool:
    """Indica se o modulo logging foi desmontado ou esta inacessivel."""
    if logging is None:
        return True
    try:
        root = logging.getLogger()
    except Exception:
        return True
    return root is None


def _logging_globally_desconfigured() -> bool:
    """Indica se loggers globais perderam handlers durante finalizacao do interpretador."""
    if not _interpreter_finalizing():
        return False
    try:
        manager = getattr(logging.Logger, "manager", None)
        if manager is None:
            return True
        return not logging.root.handlers
    except Exception:
        return True


def _should_delegate_to_native_hook() -> bool:
    """Indica se o excepthook nativo deve assumir sem log estruturado da aplicacao."""
    return (
        _logging_module_unavailable() or _logging_globally_desconfigured() or sys is None or _interpreter_finalizing()
    )


def _exception_is_shutdown_noise(
    exc_type: type[BaseException],
    exc_value: BaseException,
) -> bool:
    """Indica excecao benigna de cancelamento ou loop fechado no desmonte assincrono."""
    if exc_type in (SystemExit, GeneratorExit, KeyboardInterrupt):
        return True
    if exc_type is asyncio.CancelledError:
        return True
    message = str(exc_value)
    if any(marker in message for marker in _SHUTDOWN_EXC_MARKERS):
        return True
    if exc_type is RuntimeError and ("Event loop is closed" in message or "cannot schedule new futures" in message):
        return True
    return exc_type is AttributeError and ("call_exception_handler" in message or "NoneType" in message)


def _invoke_original_excepthook(
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_tb: types.TracebackType | None,
) -> None:
    """Delega ao excepthook nativo sem propagar falhas do proprio hook."""
    try:
        _original_excepthook(exc_type, exc_value, exc_tb)
    except BaseException:
        return


def _shutdown_safe_excepthook(
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_tb: types.TracebackType | None,
) -> None:
    """Barreira defensiva contra Error in sys.excepthook no desmonte Windows."""
    try:
        if _should_delegate_to_native_hook():
            _invoke_original_excepthook(exc_type, exc_value, exc_tb)
            return
        if _exception_is_shutdown_noise(exc_type, exc_value):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_closed():
            return
        _invoke_original_excepthook(exc_type, exc_value, exc_tb)
    except BaseException:
        try:
            sys.exit(0)
        except BaseException:
            return


def install_shutdown_excepthook() -> None:
    """Instala excepthook que neutraliza ruido de GC no desmonte assincrono Windows."""
    sys.excepthook = _shutdown_safe_excepthook


def _emit_fatal_startup_error(exc: BaseException) -> None:
    """Emite erro fatal no stderr quando streams ainda estao abertos."""
    try:
        stderr = getattr(sys, "stderr", None)
        if stderr is None or getattr(stderr, "closed", False):
            return
        print(f"CRITICAL | Falha fatal no motor: {exc}", file=stderr, flush=True)
    except Exception:
        return


@contextmanager
def engine_instance_lock(path: Path) -> Iterator[None]:
    """Reserva o arquivo de trava até o término do processo do motor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if sys.platform == "win32":
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Não foi possível reservar a trava do motor. Verifique se já existe uma instância em execução."
            ) from exc
        yield


async def main(*, shadow_m1: bool = False, cli: bool = False) -> int:
    """Carrega configuracao, autentica e executa o loop principal do motor."""
    ensure_polars_max_threads()
    config, logger = load_engine_config()
    if shadow_m1:
        if config["trading"]["mode"] != "demo" or config["data_handler"]["micro_granularity"] != 60:
            raise ValueError("A comparação em sombra exige demo M1")
        config = {**config, "laya": {**config["laya"], "execution_mode": "shadow"}}
        logger.info("SHADOW_M1_DEPRECATED | modo legado mantido apenas para paridade; use UnifiedShadowRuntime")
        logger.info("SHADOW_M1 | comparação em memória | compras bloqueadas")
    otlp_endpoint = str((config.get("telemetry") or {}).get("otlp_endpoint") or "").strip()
    if otlp_endpoint:
        os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", otlp_endpoint)
    runtime_composition = None
    if "anchor" in config:
        runtime_composition = compose_runtime_adapters(
            parse_typed_settings(config, strict=True, reject_embedded_secrets=True)
        )
    auth = create_authenticated_auth(config, logger)
    if auth is None:
        return 1

    orchestrator = Orchestrator(config, auth)
    if runtime_composition is not None:
        orchestrator.runtime_composition = runtime_composition
        orchestrator.typed_settings = runtime_composition.settings
        orchestrator.config_hash = runtime_composition.settings.config_hash
    ran_cleanly = False
    try:
        await orchestrator.run()
        reason = getattr(orchestrator, "shutdown_reason", None)
        ran_cleanly = bool(orchestrator.running or (isinstance(reason, str) and reason.strip()))
    except (asyncio.CancelledError, KeyboardInterrupt):
        return 130
    except Exception as exc:
        logger.critical("Motor interrompido por erro inesperado (%s).", type(exc).__name__)
        return 1
    finally:
        if cli:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        await orchestrator.stop()

    if not ran_cleanly:
        logger.critical(
            "Motor encerrou antes do loop principal. Veja INIT (PAT, OTP, stream) e %s",
            REPO_ROOT / ".env",
        )
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--shadow-m1", action="store_true", help="Compara modelos M1 em demo sem compras")
    options = parser.parse_args()
    silence_asyncio_debug()
    install_shutdown_excepthook()
    try:
        with engine_instance_lock(engine_instance_lock_path()):
            status = run_async(main(shadow_m1=options.shadow_m1, cli=True))
            sys.exit(0 if status == 130 else status)
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception as exc:
        _emit_fatal_startup_error(exc)
        sys.exit(1)
