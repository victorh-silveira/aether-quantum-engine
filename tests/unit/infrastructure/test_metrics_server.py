"""Testes unitarios para o mini-servidor assincrono de metricas."""

import asyncio
from types import SimpleNamespace

import pytest

from src.application.services.quant_metrics_collector import QuantMetricsCollector
from src.infrastructure.telemetry.metrics_server import MetricsServer
from src.infrastructure.telemetry.otel_business_instrumentor import BusinessMetricsInstrumentor


@pytest.mark.asyncio
async def test_metrics_server_start_request_and_stop():
    collector = QuantMetricsCollector(initial_balance=5000.0)
    collector.record_cycle(is_execution=True)

    socket = SimpleNamespace(is_running=True, generation=2, last_rtt_seconds=0.15, callbacks={1: object()})
    server = MetricsServer(collector, deriv_sockets={"market": socket}, host="127.0.0.1", port=9199)
    await server.start()

    reader, writer = await asyncio.open_connection("127.0.0.1", 9199)
    writer.write(b"GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await writer.drain()

    data = await reader.read()
    writer.close()
    await writer.wait_closed()
    await server.stop()

    resp = data.decode("utf-8")
    assert "HTTP/1.1 200 OK" in resp
    assert "aether_current_balance_usd 5000.0" in resp
    assert 'aether_deriv_ws_up{channel="market"} 1' in resp
    assert 'aether_deriv_ws_connections_total{channel="market"} 2' in resp
    assert 'aether_deriv_ws_last_rtt_seconds{channel="market"} 0.15' in resp
    assert 'aether_deriv_ws_pending_requests{channel="market"} 1' in resp


@pytest.mark.asyncio
async def test_metrics_server_with_business_instrumentor():
    collector = QuantMetricsCollector(initial_balance=8000.0)
    instrumentor = BusinessMetricsInstrumentor()
    instrumentor.update_balance(8000.0)
    instrumentor.record_trade("1HZ75V", "PUT", is_win=True, profit_usd=85.0, predicted_prob=0.7)

    server = MetricsServer(collector, instrumentor=instrumentor, host="127.0.0.1", port=9197)
    await server.start()

    reader, writer = await asyncio.open_connection("127.0.0.1", 9197)
    writer.write(b"GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await writer.drain()

    data = await reader.read(4096)
    writer.close()
    await writer.wait_closed()
    await server.stop()

    resp = data.decode("utf-8")
    assert "HTTP/1.1 200 OK" in resp
    assert "aether_trading_balance_usd 8085.0" in resp
    assert 'aether_trading_contracts_total{symbol="1HZ75V",direction="PUT",outcome="WIN"} 1' in resp


@pytest.mark.asyncio
async def test_metrics_server_not_found():
    collector = QuantMetricsCollector()
    server = MetricsServer(collector, host="127.0.0.1", port=9198)
    await server.start()

    reader, writer = await asyncio.open_connection("127.0.0.1", 9198)
    writer.write(b"GET /unknown HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    await writer.drain()

    data = await reader.read(1024)
    writer.close()
    await writer.wait_closed()
    await server.stop()

    assert "HTTP/1.1 404 Not Found" in data.decode("utf-8")


@pytest.mark.asyncio
async def test_metrics_server_handle_client_exception():
    collector = QuantMetricsCollector()
    server = MetricsServer(collector, host="127.0.0.1", port=9196)

    class BrokenReader:
        async def readline(self):
            raise ConnectionResetError("Conexao abortada")

    class BrokenWriter:
        def close(self):
            pass

        async def wait_closed(self):
            raise OSError("Falha ao fechar socket")

    await server._handle_client(BrokenReader(), BrokenWriter())


@pytest.mark.asyncio
async def test_metrics_server_start_bind_oserror():
    collector = QuantMetricsCollector()
    server1 = MetricsServer(collector, host="127.0.0.1", port=9195)
    await server1.start()

    server2 = MetricsServer(collector, host="127.0.0.1", port=9195)
    await server2.start()
    assert server2._server is None

    await server2.stop()
    await server1.stop()


@pytest.mark.asyncio
async def test_metrics_server_records_event_loop_lag_and_gpu_vram(monkeypatch):
    import sys
    from types import SimpleNamespace

    from src.infrastructure.telemetry.otel_business_instrumentor import BusinessMetricsInstrumentor

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (2048, 4096)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    collector = QuantMetricsCollector()
    inst = BusinessMetricsInstrumentor()
    server = MetricsServer(collector, instrumentor=inst, host="127.0.0.1", port=9194)

    class _Reader:
        async def readline(self):
            return b"GET /metrics HTTP/1.1\r\n"

    class _Writer:
        def __init__(self) -> None:
            self.payload = b""

        def write(self, data: bytes) -> None:
            self.payload += data

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    writer = _Writer()
    await server._handle_client(_Reader(), writer)
    text = writer.payload.decode("utf-8")
    assert "aether_sre_event_loop_lag_ms" in text
    assert "aether_gpu_vram_free_bytes 2048" in text
    assert "aether_gpu_vram_total_bytes 4096" in text

    inst.runtime.record_laya_inference(120.0, tokens=390, dropped=0, trace_id="0123456789abcdef0123456789abcdef")

    class _ExemplarReader:
        async def readline(self):
            return b"GET /metrics/exemplars HTTP/1.1\r\n"

    ex_writer = _Writer()
    await server._handle_client(_ExemplarReader(), ex_writer)
    ex_text = ex_writer.payload.decode("utf-8")
    assert "application/openmetrics-text; version=1.0.0; charset=utf-8" in ex_text
    assert '# {trace_id="0123456789abcdef0123456789abcdef"} 1' in ex_text
    assert "# EOF" in ex_text


@pytest.mark.asyncio
async def test_metrics_server_handles_cuda_mem_get_info_error(monkeypatch):
    """Falha em torch.cuda.mem_get_info nao pode derrubar o endpoint /metrics."""
    import sys
    from types import SimpleNamespace

    def _raise_cuda():
        raise RuntimeError("CUDA driver error")

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=_raise_cuda))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    collector = QuantMetricsCollector()
    inst = BusinessMetricsInstrumentor()
    server = MetricsServer(collector, instrumentor=inst, host="127.0.0.1", port=9193)

    class _Reader:
        async def readline(self):
            return b"GET /metrics HTTP/1.1\r\n"

    class _Writer:
        def __init__(self) -> None:
            self.payload = b""

        def write(self, data: bytes) -> None:
            self.payload += data

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            return None

        async def wait_closed(self) -> None:
            return None

    writer = _Writer()
    await server._handle_client(_Reader(), writer)
    assert "HTTP/1.1 200 OK" in writer.payload.decode("utf-8")
