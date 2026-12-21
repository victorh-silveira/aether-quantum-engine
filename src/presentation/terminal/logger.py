"""Configuracao de log de terminal para o Aether Engine."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import io
import logging
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from textwrap import wrap

from src.presentation.terminal.log_context import format_standard_log_prefix
from src.presentation.terminal.settle_log import extract_settle_channel
from src.shared.log_levels import LEVEL_FILES


def configure_stream_unbuffered(stream: object) -> None:
    """Configura line buffering e write through no stream se disponivel."""
    reconfig = getattr(stream, "reconfigure", None)
    if callable(reconfig):
        with contextlib.suppress(io.UnsupportedOperation, AttributeError, ValueError):
            reconfig(line_buffering=True, write_through=True)


class _FlushStreamHandler(logging.StreamHandler):
    """Handler de stream que faz flush apos cada registro (melhor para terminal)."""

    def emit(self, record):
        """Envia o registro ao stream e chama flush."""
        super().emit(record)
        self.flush()


class BlankLineSquasher(logging.Filter):
    """Filtro que descarta linhas em branco consecutivas ou no inicio da sessao."""

    def __init__(self) -> None:
        """Inicializa o filtro considerando o inicio da sessao como linha em branco."""
        super().__init__()
        self._last_blank = True

    def filter(self, record: logging.LogRecord) -> bool:
        """Permite linha em branco apenas apos uma linha com conteudo."""
        blank = not str(record.getMessage() or "").strip()
        if blank and self._last_blank:
            return False
        self._last_blank = blank
        return True


class SettlementSpamFilter(logging.Filter):
    """Suprime repeticoes SETTLE/WARMUP/EXECUTION_FLOW no mesmo segundo por canal."""

    def __init__(self) -> None:
        """Inicializa o filtro com cache de ultima chave por tick."""
        super().__init__()
        self._last_seen: dict[str, int] = {}

    def _channel(self, msg: str) -> str | None:
        """Resolve canal estavel a partir da mensagem SETTLE/WARMUP/FLOW."""
        settle = extract_settle_channel(msg)
        if settle:
            return f"settle:{settle}"
        markers = (
            ("enfileirado no Redis", "settle_enqueue"),
            ("Enfileirando contrato", "settle_broker"),
            ("Erro ao ler fila de prioridade do Redis", "settle_read"),
            ("Falha ao enfileirar no Redis", "settle_enqueue_err"),
            ("[AETHER] EXECUTION_FLOW |", "execution_flow"),
            ("[AETHER] WARMUP |", "warmup_poll"),
        )
        for needle, channel in markers:
            if needle in msg:
                return channel
        return None

    def filter(self, record: logging.LogRecord) -> bool:
        """Descarta spam do mesmo canal no mesmo segundo."""
        if record.levelno >= logging.ERROR:
            return True
        msg = str(record.getMessage() or "")
        channel = self._channel(msg)
        if channel is None:
            return True
        try:
            loop = asyncio.get_running_loop()
            tick = int(loop.time())
        except RuntimeError:
            tick = int(time.time())
        key = f"{record.levelno}:{channel}"
        if self._last_seen.get(key) == tick:
            return False
        self._last_seen[key] = tick
        return True


class AetherFormatter(logging.Formatter):
    """Formata severidade e contexto sem alterar o registro compartilhado."""

    LEVEL_MAP = {"WARNING": "WARN", "FATAL": "CRITICAL"}

    def __init__(self, fmt: str, datefmt: str | None = None, *, width: int | None = None) -> None:
        """Define a largura do terminal e preserva registros estruturados no arquivo."""
        super().__init__(fmt, datefmt)
        self.width = width

    def format(self, record: logging.LogRecord) -> str:
        """Repete horário, severidade e contexto em cada linha física."""
        if not record.getMessage().strip():
            return ""
        record = copy.copy(record)
        record.levelname = self.LEVEL_MAP.get(record.levelname, record.levelname)
        rendered = super().format(record)
        record.message = ""
        header = self.formatMessage(record)
        prefix = header + format_standard_log_prefix()
        lines = rendered.removeprefix(header).splitlines()
        if self.width is None:
            return "\n".join(prefix + line for line in lines)
        available = max(1, self.width - len(prefix))
        return "\n".join(
            prefix + part.removeprefix("| ").removesuffix(" |")
            for line in lines
            for part in (wrap(line, available, break_on_hyphens=False) or [""])
        )


def get_logger(name: str = "AETH") -> logging.Logger:
    """Retorna logger nomeado (padrao AETH)."""
    return logging.getLogger(name)


def setup_logger(
    name: str,
    log_file: str | None = None,
    *,
    level: int = logging.INFO,
    file_level: int | None = None,
    quiet_channels: tuple[str, ...] | list[str] | None = None,
):
    """Configura logger Aether de forma idempotente (handlers nao duplicam)."""
    configure_stream_unbuffered(sys.stdout)

    logger = logging.getLogger(name)
    disk_level = level if file_level is None else file_level
    logger.setLevel(min(level, disk_level) if log_file else level)
    logger.quiet_channels = tuple(quiet_channels or ())
    configuration = (log_file, level, disk_level)
    if getattr(logger, "_aether_configured", None) == configuration:
        return logger

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.filters.clear()
    logger.propagate = False

    formatter = AetherFormatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%H:%M:%S", width=120)
    stdout_handler = _FlushStreamHandler(sys.stdout)
    stdout_handler.setFormatter(formatter)
    stdout_handler.setLevel(level)
    stdout_handler.addFilter(BlankLineSquasher())
    stdout_handler.addFilter(SettlementSpamFilter())
    logger.addHandler(stdout_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        disk_formatter = AetherFormatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        for severity, path in [
            (None, log_path),
            *(
                (number, log_path.with_name(f"{log_path.stem}.{suffix}{log_path.suffix}"))
                for number, suffix in LEVEL_FILES.items()
            ),
        ]:
            file_handler = RotatingFileHandler(
                path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8", delay=True
            )
            file_handler.setLevel(disk_level)
            if severity is not None:
                file_handler.addFilter(lambda record, expected=severity: record.levelno == expected)
            file_handler.setFormatter(disk_formatter)
            logger.addHandler(file_handler)

    logger._aether_configured = configuration
    return logger
