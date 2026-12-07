---
name: aether-observability-telemetry
description: "Auditoria de Prometheus :9100, traces OpenTelemetry/Tempo, dashboards Grafana e logs estruturados."
---

# Skill: Observabilidade & Telemetria Senior

## Endpoints e Dashboards
- **Prometheus:** `http://127.0.0.1:9100/metrics` (exporter do motor) e `http://127.0.0.1:9090` (coleta). Validar series ativas com `python -m tools.check_prometheus`.
- **Grafana (`http://127.0.0.1:3000`):** Dashboards provisionados como codigo em `infra/docker/grafana/provisioning/dashboards/`.
- **Tempo (OTLP `http://127.0.0.1:4318`):** Correlacionar `trace_id` entre `logs/engine.log` (`[cN|R_10|t=...]`), spans `aether.trading_cycle` e `contract_executions.trace_id`.

## Regras de Telemetria
- Preservar precisao integral nas metricas Prometheus (`prometheus_business_format.py`).
- Exibir 2 casas decimais nos logs Python com rotulos dinamicos vindos de `resolve_indicator_config` (`cycle_indicators_logger.py`).

Na investigação de decisões, localizar `LAYA_CONTEXT` pelo ciclo ou trace. Registrar `sig` e `rubric` antes de comparar as probabilidades de dois processos.
