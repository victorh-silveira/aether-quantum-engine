"""Configuracao de auto-instrumentacao OpenTelemetry (HTTPX, AsyncPG, Redis e Logging)."""

from __future__ import annotations

import logging
import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.asyncpg import AsyncPGInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.logging import LoggingInstrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor


_logger = logging.getLogger("AETH")
_STATE = {"initialized": False}


def resolve_otlp_traces_endpoint(endpoint: str | None = None) -> str | None:
    """Resolve URL /v1/traces a partir de argumento ou variaveis de ambiente."""
    raw = (
        endpoint
        or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    )
    if not raw or not str(raw).strip():
        return None
    url = str(raw).strip().rstrip("/")
    return url if url.endswith("/v1/traces") else f"{url}/v1/traces"


def configure_otel_auto_instrumentation(
    endpoint: str | None = None,
    *,
    service_name: str = "aether-engine",
    service_version: str = "6.0.0",
) -> bool:
    """Inicializa TracerProvider OTel e auto-instrumentacao idempotente de bibliotecas."""
    if _STATE["initialized"]:
        return True
    resource = Resource.create({"service.name": service_name, "service.version": service_version})
    provider = TracerProvider(resource=resource)
    if url := resolve_otlp_traces_endpoint(endpoint):
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=url)))
    trace.set_tracer_provider(provider)
    for instrumentor in (
        HTTPXClientInstrumentor(),
        AsyncPGInstrumentor(),
        RedisInstrumentor(),
        LoggingInstrumentor(),
    ):
        try:
            if not instrumentor.is_instrumented_by_opentelemetry:
                instrumentor.instrument()
        except Exception as exc:
            _logger.debug("OTEL_AUTO: falha ao instrumentar %s: %s", type(instrumentor).__name__, exc)
    _STATE["initialized"] = True
    return True
