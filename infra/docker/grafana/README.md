# Grafana Dashboards e Provisionamento (v6.0.0)

Provisionamento declarativo dos dashboards do motor **Laya System 1 (`R_10` M1)** na stack Docker Compose.

## Dashboards (`provisioning/dashboards/`)

- `aether_business_dashboard.json` (`aether-laya-business-v6`): KPIs de sessao, progresso de stop-win, decisao Laya (`CALL`/`PUT`), edge Kelly e contratos liquidados.
- `aether_history_dashboard.json` (`aether-laya-history-v6`): calibracao quantitativa (Brier, ECE, Z-score, drift) e auditoria SQL por coorte no TimescaleDB (`contract_executions` e `contract_label_audit`).
- `aether_health_observability.json` (`aether-laya-sre-v6`): latencia Laya CUDA, consumo de tokens, VRAM da GPU, event loop lag `asyncio`, canais WSS Deriv e traces OpenTelemetry via Tempo.

## Datasources (`provisioning/datasources/`)

- `prometheus.yml` (`uid: prometheus`): metricas do host em `host.docker.internal:9100/metrics`.
- `timescale.yml` (`uid: timescale`): PostgreSQL/TimescaleDB `aether-core-data-timescaledb:5432`.
- `tempo.yml` (`uid: tempo`): traces OTLP em `aether-observe-traces-tempo:3200`.
