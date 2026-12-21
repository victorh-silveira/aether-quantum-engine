import io
import logging
import uuid
from unittest.mock import patch

import pytest

from src.presentation.terminal.log_context import bind_log_context, clear_log_context
from src.presentation.terminal.logger import (
    AetherFormatter,
    BlankLineSquasher,
    SettlementSpamFilter,
    _FlushStreamHandler,
    configure_stream_unbuffered,
    get_logger,
    setup_logger,
)
from src.presentation.terminal.logging_config import resolve_logging_config
from src.presentation.terminal.settle_log import extract_settle_channel, log_settle, settle_line
from src.shared.log_levels import LEVEL_FILES, TRACE


def test_aether_formatter_maps_levels_and_blank_messages():
    formatter = AetherFormatter("%(levelname)s | %(message)s")
    record = logging.LogRecord("AETH", logging.CRITICAL, "", 0, "critico", (), None)
    assert "CRIT" in formatter.format(record)
    record.levelname = "UNKNOWN"
    assert formatter.format(record).startswith("UNKNOWN")
    blank = logging.LogRecord("AETH", logging.INFO, "", 0, "   ", (), None)
    assert formatter.format(blank) == ""


def test_blank_line_squasher_allows_blank_after_content():
    squasher = BlankLineSquasher()
    first = logging.LogRecord("AETH", logging.INFO, "", 0, "ok", (), None)
    blank = logging.LogRecord("AETH", logging.INFO, "", 0, "", (), None)
    assert squasher.filter(first) is True
    assert squasher.filter(blank) is True
    assert squasher.filter(blank) is False


def test_flush_stream_handler_flushes_after_emit():
    handler = _FlushStreamHandler(io.StringIO())
    record = logging.LogRecord("AETH", logging.INFO, "", 0, "flush", (), None)
    with patch.object(handler.stream, "flush") as flush_mock:
        handler.emit(record)
    assert flush_mock.call_count >= 1


def test_configure_stream_unbuffered_scenarios():
    from unittest.mock import MagicMock

    mock_stream = MagicMock()
    configure_stream_unbuffered(mock_stream)
    mock_stream.reconfigure.assert_called_once_with(line_buffering=True, write_through=True)

    mock_stream_err = MagicMock()
    mock_stream_err.reconfigure.side_effect = io.UnsupportedOperation("unsupported")
    configure_stream_unbuffered(mock_stream_err)

    configure_stream_unbuffered(object())


def test_setup_logger_writes_to_stdout_with_flush_handler():
    buf = io.StringIO()
    name = f"AETH_utest_{uuid.uuid4().hex}"
    with patch("src.presentation.terminal.logger.sys.stdout", buf):
        log = setup_logger(name, log_file=None)
        log.info("linha_probe")
    out = buf.getvalue()
    assert "linha_probe" in out


def test_setup_logger_attaches_file_handler_when_log_file_given(tmp_path):
    buf = io.StringIO()
    name = f"AETH_utest_{uuid.uuid4().hex}"
    log_path = tmp_path / "engine.log"
    with patch("src.presentation.terminal.logger.sys.stdout", buf):
        log = setup_logger(name, log_file=str(log_path))
        log.info("persistir")
    assert "persistir" in buf.getvalue()
    texto = log_path.read_text(encoding="utf-8")
    assert "persistir" in texto


def test_severity_files_are_exclusive_and_trace_stays_off_terminal(tmp_path):
    buf = io.StringIO()
    name = f"AETH_utest_{uuid.uuid4().hex}"
    log_path = tmp_path / "engine.log"
    with patch("src.presentation.terminal.logger.sys.stdout", buf):
        log = setup_logger(name, log_file=str(log_path), file_level=TRACE)
        for severity, suffix in LEVEL_FILES.items():
            log.log(severity, "evento-%s", suffix)
        for severity, suffix in LEVEL_FILES.items():
            content = log_path.with_name(f"engine.{suffix}.log").read_text(encoding="utf-8")
            assert f"evento-{suffix}" in content
            assert content.count("evento-") == 1
            assert (f"evento-{suffix}" in buf.getvalue()) == (severity >= logging.INFO)
        assert log_path.read_text(encoding="utf-8").count("evento-") == len(LEVEL_FILES)
        setup_logger(name)
    assert resolve_logging_config({"logging": {"file_level": "TRACE"}})["file_level"] == TRACE


def test_setup_logger_keeps_real_blank_line_for_empty_message():
    buf = io.StringIO()
    name = f"AETH_utest_{uuid.uuid4().hex}"
    with patch("src.presentation.terminal.logger.sys.stdout", buf):
        log = setup_logger(name, log_file=None)
        log.info("antes")
        log.info("")
        log.info("depois")
    out = buf.getvalue()
    assert "antes" in out and "depois" in out
    assert "\n\n" in out


def test_setup_logger_squashes_consecutive_and_leading_blank_lines():
    buf = io.StringIO()
    name = f"AETH_utest_{uuid.uuid4().hex}"
    with patch("src.presentation.terminal.logger.sys.stdout", buf):
        log = setup_logger(name, log_file=None)
        log.info("")
        log.info("primeira")
        log.info("")
        log.info("")
        log.info("")
        log.info("segunda")
    out = buf.getvalue()
    lines = out.splitlines()
    assert lines[0].endswith("primeira")
    assert lines[1] == ""
    assert lines[2].endswith("segunda")
    assert len(lines) == 3


def test_settlement_spam_filter_dedupes_identical_settle_lines():
    filt = SettlementSpamFilter()
    rec1 = logging.LogRecord(
        "AETH",
        logging.WARNING,
        "",
        0,
        "SETTLE.settle_broker: Broker offline. Enfileirando contrato 1 no Redis.",
        (),
        None,
    )
    rec2 = logging.LogRecord(
        "AETH",
        logging.WARNING,
        "",
        0,
        "SETTLE.settle_broker: Broker offline. Enfileirando contrato 2 no Redis.",
        (),
        None,
    )
    rec3 = logging.LogRecord("AETH", logging.INFO, "", 0, "[CLUSTER] || M10 || R_10: PUT", (), None)
    assert filt.filter(rec1) is True
    assert filt.filter(rec2) is False
    assert filt.filter(rec3) is True


@pytest.mark.asyncio
async def test_settlement_spam_filter_with_running_loop():
    filt = SettlementSpamFilter()
    rec1 = logging.LogRecord("AETH", logging.INFO, "", 0, "[AETHER] WARMUP | aguardando ticks vivos da Deriv", (), None)
    rec2 = logging.LogRecord("AETH", logging.INFO, "", 0, "[AETHER] WARMUP | aguardando ticks vivos da Deriv", (), None)
    assert filt.filter(rec1) is True
    assert filt.filter(rec2) is False


def test_setup_logger_idempotent_handlers():
    name = f"AETH_utest_{uuid.uuid4().hex}"
    with patch("src.presentation.terminal.logger.sys.stdout", io.StringIO()):
        first = setup_logger(name, log_file=None)
        count = len(first.handlers)
        second = setup_logger(name, log_file=None)
    assert first is second
    assert len(second.handlers) == count


def test_get_logger_default_name():
    assert get_logger().name == "AETH"


def test_resolve_logging_config_defaults_and_quiet():
    cfg = resolve_logging_config({})
    assert cfg["level"] == logging.INFO
    assert cfg["log_file"] == "logs/engine.log"
    assert cfg["quiet_channels"] == ()
    armed = resolve_logging_config(
        {"logging": {"level": "DEBUG", "quiet_channels": ["settle_enqueue", "unknown_drop"]}}
    )
    assert armed["level"] == logging.DEBUG
    assert armed["quiet_channels"] == ("settle_enqueue",)


def test_log_settle_quiet_channel_uses_debug():
    name = f"AETH_utest_{uuid.uuid4().hex}"
    log = logging.getLogger(name)
    log.handlers.clear()
    log.setLevel(logging.DEBUG)
    log.quiet_channels = ("settle_enqueue",)
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setLevel(logging.DEBUG)
    log.addHandler(handler)
    log_settle(log, "settle_enqueue", "Contrato %s", 7)
    assert "SETTLE.settle_enqueue:" in buf.getvalue()
    assert extract_settle_channel(settle_line("settle_enqueue", "x")) == "settle_enqueue"


def test_aether_formatter_prefixes_context_without_breaking_cluster():
    clear_log_context()
    bind_log_context(cycle_id=3, symbol="R_10")
    formatter = AetherFormatter("%(levelname)s | %(message)s")
    record = logging.LogRecord("AETH", logging.INFO, "", 0, "[CLUSTER] || M10 || R_10: PUT", (), None)
    out = formatter.format(record)
    clear_log_context()
    assert "[c3|R_10|t=-]" in out
    assert "[CLUSTER]" in out


def test_format_log_context_prefix_partial_fields():
    from src.presentation.terminal.log_context import format_log_context_prefix

    clear_log_context()
    bind_log_context(cycle_id=9)
    assert format_log_context_prefix() == "[c9] "
    clear_log_context()
    bind_log_context(symbol="R_10")
    assert format_log_context_prefix() == "[R_10] "
    clear_log_context()
    assert format_log_context_prefix() == ""


def test_resolve_logging_config_level_int_and_invalid():
    assert resolve_logging_config({"logging": {"level": 10}})["level"] == 10
    assert resolve_logging_config({"logging": {"level": "NOT_A_LEVEL"}})["level"] == logging.INFO
    assert resolve_logging_config({"logging": "bad"})["log_file"] == "logs/engine.log"
    assert resolve_logging_config(None)["level"] == logging.INFO


def test_extract_settle_channel_edge_cases():
    assert extract_settle_channel("nope") is None
    assert extract_settle_channel("SETTLE.only") is None
    assert extract_settle_channel("SETTLE.: msg") is None
    assert extract_settle_channel("SETTLE.settle_read: x") == "settle_read"


def test_live_monitor_cluster_regex_still_matches_prefixed_line():
    import re

    cluster_re = re.compile(
        r"\[CLUSTER\](?:\s*\|\|)?\s+(?P<tf>\S+)\s+\|\|\s+(?P<body>.+)$",
        re.IGNORECASE,
    )
    line = "12:00:00 | INFO | [c3|R_10] [CLUSTER] || M10 || R_10: PUT (Prob: 0.55 Cal: 0.60)"
    match = cluster_re.search(line)
    assert match is not None
    assert match.group("tf") == "M10"


def test_linhas_longas_repetem_horario_ciclo_simbolo_e_trace(monkeypatch):
    monkeypatch.setattr("src.presentation.terminal.log_context.current_trace_id", lambda: "fe588b44cafebabe")
    bind_log_context(cycle_id=2, symbol="R_10")
    try:
        formatter = AetherFormatter("%(asctime)s | %(levelname)-8s | %(message)s", "%H:%M:%S", width=120)
        fields = " | ".join(f"campo{i}={i:.2f}" for i in range(20))
        token = "a" * 180
        record = logging.LogRecord("AETH", logging.WARNING, "", 0, f"DIAGNOSTICO | {fields}\n{token}", (), None)
        lines = formatter.format(record).splitlines()
        prefix = lines[0].split("DIAGNOSTICO")[0]
        assert "[c2|R_10|t=fe588b44]" in prefix
        assert all(line.startswith(prefix) and len(line) <= 120 for line in lines)
        assert all(f"campo{i}={i:.2f}" in "\n".join(lines) for i in range(20))
        assert sum(line[len(prefix) :].count("a") for line in lines if set(line[len(prefix) :]) == {"a"}) == len(token)
    finally:
        clear_log_context()


def test_arquivo_preserva_payload_estruturado_e_prefixa_multilinhas():
    formatter = AetherFormatter("%(levelname)s | %(message)s")
    payload = '{"id":"' + "x" * 150 + '"}'
    record = logging.LogRecord("AETH", logging.INFO, "", 0, f"LAYA_STUDY | {payload}\ncontinuação", (), None)
    first, second = formatter.format(record).splitlines()
    assert first == f"INFO | [c-|-|t=-] LAYA_STUDY | {payload}"
    assert second == "INFO | [c-|-|t=-] continuação"


def test_trace_do_ciclo_prevalece_sobre_trace_herdado(monkeypatch):
    monkeypatch.setattr("src.presentation.terminal.log_context.current_trace_id", lambda: "7a28780a")
    formatter = AetherFormatter("%(levelname)s | %(message)s", width=120)
    record = logging.LogRecord("AETH", logging.INFO, "", 0, "SHADOW_CONTEXT", (), None)
    try:
        bind_log_context(cycle_id=2, symbol="R_10", trace_id="6fdd3124")
        assert formatter.format(record) == "INFO | [c2|R_10|t=6fdd3124] SHADOW_CONTEXT"
        bind_log_context(cycle_id=3, trace_id="")
        assert formatter.format(record) == "INFO | [c3|R_10|t=-] SHADOW_CONTEXT"
    finally:
        clear_log_context()
