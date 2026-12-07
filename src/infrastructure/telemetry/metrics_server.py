"""Servidor HTTP assincrono embutido para exposicao de metricas ao Prometheus."""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import TYPE_CHECKING, Any

from src.infrastructure.telemetry.prometheus_exporter import PrometheusMetricsExporter


if TYPE_CHECKING:
    from src.application.services.quant_metrics_collector import QuantMetricsCollector

logger = logging.getLogger("AETH")


class MetricsServer:
    """Mini servidor assincrono para scrape de telemetria sem frameworks pesados."""

    def __init__(
        self,
        collector: QuantMetricsCollector,
        *,
        instrumentor: Any | None = None,
        deriv_sockets: dict[str, Any] | None = None,
        host: str = "127.0.0.1",
        port: int = 9100,
    ) -> None:
        """Inicializa servidor com referencia ao coletor e instrumentador de negocio."""
        self._collector = collector
        self._instrumentor = instrumentor
        self._deriv_sockets = deriv_sockets or {}
        self._host = str(host)
        self._port = int(port)
        self._server: asyncio.Server | None = None

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Trata requisicao HTTP pura respondendo com payload OpenMetrics consolidado."""
        try:
            line = await reader.readline()
            req_line = line.decode("utf-8", errors="ignore").strip()

            if req_line.startswith("GET /metrics/exemplars"):
                runtime = getattr(self._instrumentor, "runtime", None)
                total = int(getattr(runtime, "laya_trace_events_total", 0) or 0)
                trace_id = getattr(runtime, "last_trace_id", None)
                ex = f' # {{trace_id="{trace_id}"}} {total}' if trace_id else ""
                body = (
                    "# TYPE aether_laya_trace_events counter\n"
                    "# HELP aether_laya_trace_events Ciclos Laya com trace_id no Tempo.\n"
                    f'aether_laya_trace_events_total{{symbol="R_10"}} {total}{ex}\n'
                    "# EOF\n"
                )
                resp = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/openmetrics-text; version=1.0.0; charset=utf-8\r\n"
                    f"Content-Length: {len(body.encode('utf-8'))}\r\n"
                    "Connection: close\r\n\r\n"
                    f"{body}"
                )
            elif req_line.startswith("GET /metrics"):
                if self._instrumentor is not None and hasattr(self._instrumentor, "runtime"):
                    t0 = asyncio.get_running_loop().time()
                    await asyncio.sleep(0)
                    lag_ms = max(0.0, (asyncio.get_running_loop().time() - t0) * 1000.0)
                    self._instrumentor.runtime.record_event_loop_lag(lag_ms)
                    torch_mod = sys.modules.get("torch")
                    if torch_mod is not None and torch_mod.cuda.is_available():
                        try:
                            free_b, total_b = torch_mod.cuda.mem_get_info()
                            self._instrumentor.runtime.record_gpu_vram(int(free_b), int(total_b))
                        except Exception as exc:
                            logger.debug("VRAM CUDA indisponivel: %s", exc)
                body = PrometheusMetricsExporter.format_metrics(self._collector)
                if self._instrumentor is not None and hasattr(self._instrumentor, "format_prometheus_metrics"):
                    body += self._instrumentor.format_prometheus_metrics()
                for channel, socket in self._deriv_sockets.items():
                    label = f'{{channel="{channel}"}}'
                    body += (
                        f"\naether_deriv_ws_up{label} {int(socket.is_running)}\n"
                        f"aether_deriv_ws_connections_total{label} {socket.generation}\n"
                        f"aether_deriv_ws_last_rtt_seconds{label} {socket.last_rtt_seconds}\n"
                        f"aether_deriv_ws_pending_requests{label} {len(socket.callbacks)}\n"
                    )
                resp = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/plain; version=0.0.4\r\n"
                    f"Content-Length: {len(body.encode('utf-8'))}\r\n"
                    "Connection: close\r\n\r\n"
                    f"{body}"
                )
            else:
                resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"

            writer.write(resp.encode("utf-8"))
            await writer.drain()
        except Exception as exc:
            logger.debug("METRICS_SERVER: Erro ao atender cliente: %s", exc)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception as exc:
                logger.debug("METRICS_SERVER: Erro ao fechar writer: %s", exc)

    async def start(self) -> None:
        """Inicia socket assincrono no loop do host."""
        try:
            self._server = await asyncio.start_server(self._handle_client, self._host, self._port)
            logger.info("METRICS_SERVER: Rodando em http://%s:%d/metrics", self._host, self._port)
        except OSError as exc:
            logger.warning("METRICS_SERVER: Nao foi possivel vincular porta %d: %s", self._port, exc)
            self._server = None

    async def stop(self) -> None:
        """Encerra servidor liberando o socket."""
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
