"""Testes unitarios para auto-instrumentacao OpenTelemetry."""

from __future__ import annotations

from types import SimpleNamespace

from src.infrastructure.telemetry import otel_auto


def test_resolve_otlp_traces_endpoint(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert otel_auto.resolve_otlp_traces_endpoint(None) is None
    assert otel_auto.resolve_otlp_traces_endpoint("http://127.0.0.1:4318") == "http://127.0.0.1:4318/v1/traces"
    assert (
        otel_auto.resolve_otlp_traces_endpoint("http://127.0.0.1:4318/v1/traces") == "http://127.0.0.1:4318/v1/traces"
    )


def test_configure_otel_auto_instrumentation_idempotent_and_safe(monkeypatch):
    monkeypatch.setattr(otel_auto, "_STATE", {"initialized": False})
    set_calls = []
    monkeypatch.setattr(otel_auto.trace, "set_tracer_provider", set_calls.append)

    class _OkInst:
        is_instrumented_by_opentelemetry = False

        def instrument(self):
            set_calls.append("inst")

    class _FailInst:
        is_instrumented_by_opentelemetry = False

        def instrument(self):
            raise RuntimeError("boom")

    monkeypatch.setattr(otel_auto, "HTTPXClientInstrumentor", _OkInst)
    monkeypatch.setattr(otel_auto, "AsyncPGInstrumentor", _FailInst)
    monkeypatch.setattr(otel_auto, "RedisInstrumentor", _OkInst)
    monkeypatch.setattr(otel_auto, "LoggingInstrumentor", _OkInst)
    monkeypatch.setattr(
        otel_auto,
        "OTLPSpanExporter",
        lambda endpoint: SimpleNamespace(
            endpoint=endpoint,
            export=lambda _spans: None,
            shutdown=lambda: None,
            force_flush=lambda _timeout=None: True,
        ),
    )

    assert otel_auto.configure_otel_auto_instrumentation("http://127.0.0.1:4318") is True
    assert otel_auto.configure_otel_auto_instrumentation("http://127.0.0.1:4318") is True
    assert len(set_calls) >= 2
