---
name: aether-orchestrator-ops
description: "Operacao do orquestrador M5, conexao Deriv WSS, settlement Redis ZSET e stack Docker (WSL)."
---

# Skill: Aether Orchestrator & Infra Stack

Procedimento operacional padrao para inicializacao da infraestrutura, execucao do orquestrador M5, reconciliacao de ordens na Deriv API e liquidacao idempotente no **Aether Quantum Engine** em ambiente **WSL Linux (Bash)**.

---

## 1. Runbook de Operacao Diaria (WSL Bash)

A operacao diaria exige a stack Docker (`core,telemetry` — 6 containers: `redis`, `timescaledb`, `minio`, `prometheus`, `tempo`, `grafana`) ativa antes do disparo do motor continuo:

| Etapa | Comando | Objetivo e Verificacao |
| :--- | :--- | :--- |
| **1. Infraestrutura** | `make docker-up` | Inicializa e valida a saude dos 6 containers oficiais dos perfis `core,telemetry`. |
| **2. Runtime GPU** | `make app-cuda-runtime-check` | Verifica disponibilidade de GPU CUDA e integridade do modelo base Laya sem envio de ordens. |
| **3. Motor Continuo** | `make app-run` | Inicia o ciclo continuo M5 no ativo `R_10` (CPython 3.13, Conda `deriv-api`). |
| **4. Monitoramento** | `make docker-logs` | Acompanha em tempo real os logs dos servicos de persistencia e telemetria. |

---

## 2. Arquitetura e Diagnostico de Ciclo, WSS e Settlement

Toda intervencao ou diagnostico operacional deve respeitar os contratos abaixo:

| Componente | Modulo / Configuracao | Contrato Operacional |
| :--- | :--- | :--- |
| **Orquestrador M5** | `src/application/services/orchestrator/trading_cycle_entry.py` | Exige velas M5 fechadas e contiguas (`250` barras, warmup minimo de `51`, `max_entry_delay_seconds: 15`, sem fallback diario). |
| **Deriv WSS e Ordens** | `PurchaseIntent` (`portfolio` / `profit_table`) | Protege a janela critica entre `proposal` e `buy`; quedas ou timeouts de socket disparam reconciliacao automatica via `portfolio` e `profit_table`. |
| **Settlement Idempotente** | Redis ZSET (`hiredis`) + TimescaleDB (`asyncpg`) | Polling configurado com `settlement_poll_seconds: 1.0` e `settlement_post_expiry_slack_seconds: 2.0`, persistindo historico em `contract_executions` e `ohlc_bars`. |
| **Telemetria Integrada** | Prometheus (`:9100/metrics`), Grafana (`:3000`), Tempo (OTLP) | Correlacao ponta a ponta via `trace_id` por ciclo M5 entre logs Python, spans OTLP e banco de dados. |

---

## 3. Contratos de Cotacao, Vetos Economicos e Recotacao

- **Separacao de Vetos Economicos (`SKIP`):** Na analise de frequencia e auditoria de sessoes, distinguir explicitamente `sem_edge_kelly` de `stake_kelly_inviavel`. Todo evento `SKIP` economico deve registrar obrigatoriamente o `payout` liquido, o `equilibrio` e o `edge` calculado.
- **Convergencia por Recotacao Conservadora (`KELLY_RECOTACAO`):** Quando a recotacao convergir pelo valor conservador na quarta tentativa, o orquestrador deve emitir o evento `KELLY_RECOTACAO` registrando a quarta tentativa, a stake efetiva aplicada e o alvo calculado.
- **Protecao Pre-Cotacao:** Ciclos vetados pela politica tecnica antes da consulta de cotacao devem registrar stake zero sem acionar a API de propostas da Deriv.

---

## 4. Criterios de Aceite (Definition of Done)

Antes de encerrar qualquer tarefa de manutencao ou operacao no orquestrador, confirmar:

1. Stack Docker `core,telemetry` com todos os **6 containers** saudaveis e `make app-cuda-runtime-check` aprovado.
2. Reconciliacao `PurchaseIntent` e fila Redis ZSET (`hiredis`) operando sem duplicidade em `contract_executions`.
3. Eventos `SKIP` economicos (separando `sem_edge_kelly` e `stake_kelly_inviavel`) e `KELLY_RECOTACAO` auditaveis nos logs e correlacionados por `trace_id`.
4. Suite `make app-lint` e `make app-test` com **100% de cobertura** em `src/`, arquivos `.md`/`.mdc` sincronizados (`aether-surface-sync`) e zero emojis nos artefatos.

Na auditoria agendada no startup ou no reconnect, verificar se compras `pending` e resultados `inferred_rest` do modo ativo convergem para o resultado oficial no TimescaleDB.
