# Infraestrutura Docker do Aether (v6.0.0 — Laya System 1)

Stack **hibrida**: motor Python 3.13 + asyncio + Laya (`convaiinnovations/laya` em PyTorch CUDA) executando no host; servicos de estado, banco e observabilidade isolados em 6 containers Docker endurecidos.

## Containers e Perfis

- **Perfil `core`:**
  - `aether-core-cache-redis:7.4.2`: Redis com AOF (`appendfsync everysec`), `maxmemory 200mb`, `noeviction` e `cap_drop: [ALL]`.
  - `aether-core-data-timescaledb:2.28.2`: TimescaleDB (PG16) com tuning dedicado (`shared_buffers=256MB`, `effective_cache_size=768MB`, `timescaledb.telemetry_level=off`), compressao/retencao e saneamento v6.0.0 (`011_laya_v6_audit_and_cleanup.sql`).
  - `aether-core-storage-minio:2026-08-04`: Object storage S3 local com endpoint de metricas Prometheus habilitado.
- **Perfil `telemetry`:**
  - `aether-observe-metrics-prometheus:2.50.1`: scrape em `host.docker.internal:9100/metrics` com retencao limitada (`15d` / `512MB`).
  - `aether-observe-dashboards-grafana:10.3.3`: 3 dashboards provisionados para Laya (`R_10` M1), TimescaleDB e SRE/Tempo.
  - `aether-observe-traces-tempo:2.7.2`: receptor OTLP HTTP (`4318`) e consulta TraceQL (`3200`) com retencao de `24h`.

## Comandos Rapidos

```bash
make docker-up          # Sobe todos os 6 containers (core + telemetry)
make docker-ps          # Status e healthchecks dos containers
make docker-smoke       # Smoke test completo da stack
make docker-down        # Encerra os containers preservando volumes
```

Portas locais em `127.0.0.1`: Redis `6379` (ou `${REDIS_PORT}`), TimescaleDB `5432`, MinIO `9000/9001`, Grafana `3000` (ou `${GRAFANA_PORT}`), Prometheus `9090`, Tempo `3200/4318`.

A migração aditiva `012_laya_contract_labels.sql` entra na inicialização de volumes novos e na rotina `timescale-lifecycle.sh` para volumes existentes. Ela pode ser reaplicada e mantém a auditoria de contratos históricos junto das novas coortes explícitas.

**Documentacao completa:** [`docs/infra-docker.md`](../../docs/infra-docker.md)

A migração aditiva `013_laya_m1_contract_audit.sql` amplia a auditoria por período e duração, tanto no init de volumes novos quanto no lifecycle dos existentes. Ela preserva as coortes M5 e encurtada históricas. A rotina `docker-hydrate.sh` lê por padrão as granularidades M1 e D1 do SSOT.
