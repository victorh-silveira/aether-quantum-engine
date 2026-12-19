"""Regressões de estados parciais e instrumentação opcional."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.infrastructure.state.json_state_store import JsonStateStore
from src.infrastructure.state.persistence_manager import PersistenceManager
from src.infrastructure.state.redis_state_store import RedisStateStore
from src.infrastructure.state.state_manager import StateManager
from src.infrastructure.telemetry import otel_auto, otel_business_instrumentor, otel_tracer
from src.infrastructure.telemetry.prometheus_runtime_metrics import RuntimeTelemetryState
from src.presentation.terminal.logging_config import resolve_logging_config
from src.shared import asyncio_runner


@pytest.mark.asyncio
async def test_json_bundle_parcial_sem_campos_opcionais(tmp_path):
    store = JsonStateStore(tmp_path / "estado.json")
    await store.save_state_bundle(snapshot={})
    await store.save_state_bundle(snapshot={"risk": {"pending_loss": {}}})
    await store.save_state_bundle(snapshot={"risk": {"nested": {}}}, session={"id": 1})
    await store.save_state_bundle(snapshot={}, market_sig="sig", recovery_skip_counter=0)
    assert await store.get_string("market_sig") == "sig"


def test_publicacao_com_temporario_desaparecido_entre_tentativas(tmp_path, monkeypatch):
    manager = PersistenceManager(tmp_path / "estado.json")
    temp = MagicMock()
    temp.replace.side_effect = FileNotFoundError
    temp.exists.side_effect = [True] * 8 + [False]
    monkeypatch.setattr("src.infrastructure.state.persistence_manager.time.sleep", lambda *_: None)
    manager._publish_temp(temp)
    assert temp.replace.call_count == 8


@pytest.mark.asyncio
async def test_redis_reutiliza_cliente_e_hash_vazio():
    store = RedisStateStore(url="redis://exemplo")
    client = SimpleNamespace(hset=AsyncMock())
    store._client = client
    assert await store._redis() is client
    await store.set_hash("vazio", {})
    client.hset.assert_not_awaited()


def test_saldo_espelhado_ignora_mudanca_menor_que_tolerancia():
    state = StateManager()
    state.mirror_balance(100)
    state.mirror_balance(100.001)
    assert state.read_cached_balance() == 100


def test_configuracao_logging_aceita_canais_em_formato_invalido():
    assert resolve_logging_config({"logging": {"quiet_channels": None}})["quiet_channels"] == ()


def test_asyncio_policy_fora_do_windows(monkeypatch):
    monkeypatch.setattr(asyncio_runner, "os", SimpleNamespace(name="posix", environ={}))
    asyncio_runner.silence_asyncio_debug()


def test_otel_opcional_sem_sdk_e_vereditos_sem_duracao(monkeypatch):
    monkeypatch.setattr(otel_business_instrumentor, "_OTEL_SDK_AVAILABLE", False)
    instrumentor = otel_business_instrumentor.BusinessMetricsInstrumentor()
    instrumentor.mark_stop_win()
    first = instrumentor._session_stop_win_time
    instrumentor.mark_stop_win()
    assert instrumentor._session_stop_win_time == first
    instrumentor._otel_cycle_counter = MagicMock()
    instrumentor._otel_latency_histogram = MagicMock()
    instrumentor.record_cycle("R_10", is_execution=False, duration_ms=0)
    instrumentor._otel_latency_histogram.record.assert_not_called()
    instrumentor._otel_latency_histogram = None
    instrumentor.record_cycle("R_10", is_execution=False, duration_ms=1)
    instrumentor._otel_cycle_counter = None
    instrumentor.record_cycle("R_10", is_execution=False, duration_ms=1)
    instrumentor.track_contract_probability(1, float("nan"))
    assert not instrumentor._contract_predictions
    runtime = RuntimeTelemetryState()
    runtime.record_spot_slippage(0.1, vetoed=False)
    assert runtime.spot_slippage_vetos_total == 0


def test_auto_instrumentacao_sem_endpoint_e_instrumentadores_ja_ativos(monkeypatch):
    monkeypatch.setitem(otel_auto._STATE, "initialized", value=False)
    monkeypatch.setattr(otel_auto, "resolve_otlp_traces_endpoint", lambda _: None)
    monkeypatch.setattr(otel_auto, "TracerProvider", MagicMock())
    monkeypatch.setattr(otel_auto.trace, "set_tracer_provider", MagicMock())
    for name in ("HTTPXClientInstrumentor", "AsyncPGInstrumentor", "RedisInstrumentor", "LoggingInstrumentor"):
        monkeypatch.setattr(otel_auto, name, lambda: SimpleNamespace(is_instrumented_by_opentelemetry=True))
    assert otel_auto.configure_otel_auto_instrumentation()
    monkeypatch.setitem(otel_auto._STATE, "initialized", value=False)


def test_atributos_nulos_nao_sao_enviados_ao_span(monkeypatch):
    span = MagicMock()
    tracer = SimpleNamespace(start_as_current_span=lambda *a, **kw: nullcontext(span))
    monkeypatch.setattr(otel_tracer.otel_trace, "get_tracer", lambda *_: tracer)
    with otel_tracer.trace_span("teste", attributes={"ausente": None, "presente": 1}):
        pass
    span.set_attribute.assert_called_once_with("presente", 1)


@pytest.mark.asyncio
async def test_metrics_sem_cuda_mantem_resposta_prometheus(monkeypatch):
    from src.infrastructure.telemetry.metrics_server import MetricsServer

    collector = MagicMock()
    runtime = MagicMock()
    inst = SimpleNamespace(runtime=runtime)
    server = MetricsServer(collector, instrumentor=inst)
    reader = SimpleNamespace(readline=AsyncMock(return_value=b"GET /metrics HTTP/1.1\r\n\r\n"))
    writer = SimpleNamespace(write=MagicMock(), drain=AsyncMock(), close=MagicMock(), wait_closed=AsyncMock())
    monkeypatch.setitem(
        __import__("sys").modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    monkeypatch.setattr(
        "src.infrastructure.telemetry.metrics_server.PrometheusMetricsExporter.format_metrics", lambda _: ""
    )
    await server._handle_client(reader, writer)
    runtime.record_gpu_vram.assert_not_called()
    assert writer.write.call_args.args[0].startswith(b"HTTP/1.1 200")
