---
name: aether-orchestrator-ops
description: "Operacao do orquestrador M5, conexao Deriv WSS, settlement Redis ZSET e stack Docker (WSL)."
---

# Skill: Aether Orchestrator & Infra Stack

## Rotina Diaria (WSL Bash)
1. Subir stack Docker (`core,telemetry` — 6 containers): `make docker-up` (`Redis`, `TimescaleDB`, `MinIO`, `Prometheus`, `Tempo`, `Grafana`).
2. Verificar GPU CUDA + Laya: `make app-cuda-runtime-check`.
3. Iniciar motor continuo (`R_10` M5): `make app-run`.
4. Logs Docker continuos: `make docker-logs`.

## Diagnostico de Ciclo, Deriv WSS e Settlement
- **Orquestrador M5:** `src/application/services/orchestrator/trading_cycle_entry.py` exige velas M5 fechadas (`250` barras, warmup minimo `51`, `max_entry_delay_seconds: 15`).
- **Deriv WSS e Reconciliacao:** `PurchaseIntent` protege o envio de ordens; quedas de socket reconciliam via `portfolio` e `profit_table`.
- **Settlement Redis ZSET e TimescaleDB:** `settlement_poll_seconds: 1.0`, `settlement_post_expiry_slack_seconds: 2.0`, fila ZSET com `hiredis` e persistencia historica em `contract_executions` / `ohlc_bars`.
- **Telemetria:** Prometheus `:9100/metrics`, Grafana `:3000`, Tempo OTLP (`trace_id` por ciclo).

- Na análise de frequência, separar `sem_edge_kelly` de `stake_kelly_inviavel`. O evento `SKIP` econômico inclui payout líquido, equilíbrio e edge.

- Se a recotação convergir pelo valor conservador, o evento `KELLY_RECOTACAO` registra a quarta tentativa, a stake efetiva e o alvo calculado.
