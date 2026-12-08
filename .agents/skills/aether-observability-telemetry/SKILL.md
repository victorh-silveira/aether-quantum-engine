---
name: aether-observability-telemetry
description: "Auditoria de Prometheus :9100, traces OpenTelemetry/Tempo, dashboards Grafana e logs estruturados."
---

# Skill: Observabilidade & Telemetria Senior

Procedimento operacional padrao para auditoria de metricas, rastreamento distribuido por `trace_id`, validacao de dashboards provisionados e investigacao forense de decisoes do **Aether Quantum Engine**.

---

## 1. Arquitetura e Endpoints de Telemetria

Toda a pilha de observabilidade deve operar sincronizada com os contratos do motor e com o SSOT (`config/settings.json`):

| Pilar / Servico | Endpoint ou Caminho | Contrato Operacional e Validacao |
| :--- | :--- | :--- |
| **Exporter do Motor** | `http://127.0.0.1:9100/metrics` | Expoe metricas de negocio, sessao, inferencia Laya, drift (`brier`, `ece`, `wr_zscore`, `drift_alert`) e GPU CUDA com precisao integral. |
| **Prometheus Server** | `http://127.0.0.1:9090` | Coleta series temporais e exemplars. Auditar series ativas e integridade via `python -m tools.check_prometheus`. |
| **OpenTelemetry (Tempo)** | `http://127.0.0.1:4318` (OTLP) | Recebe spans `aether.trading_cycle` para rastreamento de latencia e execucao por ciclo M5. |
| **Grafana Provisionado** | `http://127.0.0.1:3000` | Dashboards versionados como codigo em `infra/docker/grafana/provisioning/dashboards/`, com grid limpo e zero paineis quebrados ou legados. |
| **Logs Estruturados** | `logs/engine.log` | Registra eventos do ciclo M5 (`LAYA_CONTEXT`, `INDICATORS`, `LAYA_DECISION`, `SKIP`) com prefixo de correlacao `[cN\|R_10\|t=...]`. |

---

## 2. Protocolo de Investigacao e Auditoria de Decisoes

Ao auditar o comportamento do motor ou comparar execucoes/experimentos, execute obrigatoriamente nesta ordem:

1. **Correlacao Ponta a Ponta (`trace_id`):** Rastrear o ciclo unificando o log Python (`[cN|R_10|t=...]`), o span `aether.trading_cycle` no Tempo (`:4318`), os exemplars no Prometheus e o registro persistido em `contract_executions.trace_id`.
2. **Identificacao de Contexto (`LAYA_CONTEXT`):** Localizar o evento `LAYA_CONTEXT` pelo numero do ciclo (`cN`) ou pelo `trace_id`.
3. **Baseline de Comparacao (`sig` e `rubric`):** Registrar e confirmar a equivalencia da assinatura do estado (`sig`) e do identificador/versao das perguntas (`rubric`) **antes** de comparar probabilidades (`P(CALL)`, `P(PUT)`) ou decisoes entre dois processos ou sessoes distintas.
4. **Auditoria de Vetos Economicos:** Em ciclos vetados apos a cotacao, distinguir explicitamente `sem_edge_kelly` de `stake_kelly_inviavel`, conferindo `payout` e `equilibrio` registrados no mesmo evento.

---

## 3. Contratos de Precisao, Logs e Dashboards

- **Precisao Integral nas Metricas (`prometheus_business_format.py`):** Nunca truncar ou arredondar valores enviados ao exporter Prometheus (`:9100/metrics`). Preservar precisao completa de ponto flutuante, IDs, epochs e contagens tecnicas.
- **Formatacao de Exibicao nos Logs (`cycle_indicators_logger.py`):** Exibir indicadores, probabilidades, confianca, latencia e valores monetarios com **2 casas decimais** nos logs Python.
- **Sincronizacao Dinamica de Rotulos:** Garantir que os rotulos de indicadores nos logs e dashboards derivem dinamicamente de `resolve_indicator_config` (alinhados ao SSOT `laya.indicators` em `config/settings.json`).
- **Governanca de Dashboards:** Qualquer ajuste em metricas ou periodos de indicadores exige revisar os arquivos JSON em `infra/docker/grafana/provisioning/dashboards/`, eliminando queries obsoletas ou series orfas.

---

## 4. Criterios de Aceite (Definition of Done)

Antes de encerrar qualquer tarefa de observabilidade ou telemetria, confirmar:

1. Execucao verde de `python -m tools.check_prometheus` sem series orfas ou perda de precisao em `:9100/metrics`.
2. Correlacao integra de `trace_id` entre `logs/engine.log`, spans `aether.trading_cycle` no Tempo e `contract_executions.trace_id`.
3. Dashboards JSON em `infra/docker/grafana/provisioning/dashboards/` validos, legiveis e sem paineis quebrados.
4. Arquivos `.md` e `.mdc` impactados atualizados (`aether-surface-sync`) e zero emojis nos artefatos.