# Inventario de Logging Aether

Mapa SSOT das fontes de log do motor continuo Laya System 1. Contrato normativo: [`engineering-observability.md`](engineering-observability.md).

## Camadas e Fontes Atuais

| Camada | Modulo | Padrao / Eventos | Notas |
| --- | --- | --- | --- |
| Presentation | [`logger.py`](../src/presentation/terminal/logger.py) | `setup_logger` / `get_logger` | logger `AETH`, zero emojis |
| Contexto | [`log_context.py`](../src/presentation/terminal/log_context.py) | `bind_log_context` | prefixo `[cN|SYM|t=...]` |
| SSOT knobs | `config/settings.json` (`logging`) | `resolve_logging_config` | `level`, `log_file`, `quiet_channels` |
| Ciclo Laya | [`cycle_indicators_logger.py`](../src/application/services/orchestrator/cycle_indicators_logger.py) | `INDICATORS`, `LAYA_DECISION`, `MODELO` | período do ciclo e bloco multilinha com duas casas decimais |
| Inferência Laya | [laya_context.py](../src/infrastructure/inference/laya_context.py) e [adaptador](../src/infrastructure/inference/laya_decision_adapter.py) | `LAYA_CONTEXT` | `g` informa o período da vela em segundos, `sig` identifica o estado, `rubric` identifica as perguntas e `dropped` conta tokens descartados do estado |
| Auditoria do ciclo | [`laya_cycle_audit.py`](../src/application/services/orchestrator/laya_cycle_audit.py) | `M1_TIMING`, `LAYA_SHADOW`, `LAYA_BB` | Período derivado da cadência. `M1_TIMING` registra o epoch da vela, latências e orçamento de entrada. |
| Decisao & Skip | [`trading_cycle_entry.py`](../src/application/services/orchestrator/trading_cycle_entry.py) | `INIT`, `SKIP \| ...`, `EXEC_ERR` | Filtro técnico antes de `proposal`. A recusa econômica após cotação informa payout, equilíbrio e edge. |
| Sizing & Ordem | [`laya_quote_sizing.py`](../src/infrastructure/handlers/laya_quote_sizing.py) e [`execution_orders.py`](../src/application/services/orchestrator/execution_orders.py) | `KELLY`, `RECOVERY`, `EXEC` | stake final revalidada na Deriv |
| Liquidacao & Stop | [`settlement_outcome.py`](../src/application/services/orchestrator/settlement_outcome.py) e [`settle_log.py`](../src/presentation/terminal/settle_log.py) | `SETTLE`, `STOP_WIN` | `STOP_WIN` disparado por `realized_session_pnl` |
| Scripts QA | `scripts/operations/clean_workspace.py` | `print` estruturado | lint, validate, test e security |

## Nomes de Logger

| Nome | Uso |
| --- | --- |
| `AETH` | motor live (`run.py` / `engine_session` / orquestrador) |
| `AETH.ops` | operacoes auxiliares e TimescaleDB |

## Telemetria Nativa

- OpenTelemetry / Prometheus embutido (`:9100/metrics` no host, `:9090` Prometheus) via `otel_business_instrumentor.py` e `prometheus_business_format.py`.
- Dashboards Grafana provisionados (`:3000`) e traces no Tempo (`:4318`).

O evento `KELLY_RECOTACAO` identifica a aceitação de uma proposta conservadora na quarta tentativa, com stake efetiva e alvo recalculado.

O evento `KELLY` identifica `source=BASE` quando o valor final vem da base percentual, inclusive na primeira ordem elegível da sessão.

`SHADOW_M1` registra a fronteira e o retorno bruto CALL/PUT em USD por dólar cotado. O resumo por modelo informa operações hipotéticas, vitórias, lucro e estado da comparação.

Confira `VIRTUAL_RESTORE` e `VIRTUAL_GATE` para rastrear as perdas e a vela. `RISK_STATUS` registra pico, queda em moeda e dívida de recuperação. Investigue `STOP` com persistência incompleta antes de retomar.
