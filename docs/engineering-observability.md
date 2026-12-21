# Observabilidade, OpenTelemetry e SRE (`v6.0.0`)

A pilha de observabilidade do Aether Quantum Engine integra **OpenTelemetry (auto-instrumentacao + instrumentacao manual)**, **Prometheus**, **Grafana Tempo**, **TimescaleDB** e **Grafana** para monitoramento em tempo real do motor **Laya System 1** (`convaiinnovations/laya`) no `R_10` M1.

---

## 1. OpenTelemetry (Auto-Instrumentacao & Spans Manuais)

Configurado em [`otel_auto.py`](../src/infrastructure/telemetry/otel_auto.py) e [`otel_tracer.py`](../src/infrastructure/telemetry/otel_tracer.py):

- **Auto-instrumentacao (`configure_otel_auto_instrumentation`):** inicializa `TracerProvider` oficial (`service.name="aether-engine"`, `service.version="6.0.0"`), exportador OTLP/HTTP para `telemetry.otlp_endpoint` (`http://127.0.0.1:4318`) e instrumentadores de `httpx`, `asyncpg`, `redis` e `logging` (correlacionando `trace_id` e `span_id`).
- **Spans Manuais (`trace_span`):** cada ciclo M1 abre um root span isolado (`new_root=True`) com `period_seconds` e `candle_epoch` e propaga contexto W3C (`traceparent`) para inferencia Laya, `quote_laya_sizing`, `SPOT_SLIP_VETO`, `trade.place_order` e liquidacao, mantendo exportacao assincrona best-effort (`flush_otlp_spans_async`).

---

## 2. Catalogo de Metricas Prometheus & SRE

Expostas em `http://0.0.0.0:9100/metrics` via [`metrics_server.py`](../src/infrastructure/telemetry/metrics_server.py), [`prometheus_business_format.py`](../src/infrastructure/telemetry/prometheus_business_format.py) e [`prometheus_runtime_metrics.py`](../src/infrastructure/telemetry/prometheus_runtime_metrics.py):

- **Sessao e Capital:** `aether_session_balance_usd`, `aether_session_profit_usd`, `aether_session_progress_pct`, `aether_trading_max_drawdown_pct`, `aether_session_stop_win_reached`.
- **Decisao & Calibracao Laya:** `aether_inference_prob`, `aether_inference_payoff_edge`, `aether_trading_stake_usd`, `aether_trading_brier_score`, `aether_trading_ece_score`, `aether_trading_predicted_call_fraction`, `aether_trading_drift_alert`.
- **SRE, GPU CUDA & Execucao:** `aether_laya_signal_period_seconds` (período da última inferência), `aether_laya_inference_latency_ms`, `aether_laya_context_tokens`, `aether_laya_context_dropped_total`, `aether_gpu_vram_free_bytes`, `aether_gpu_vram_total_bytes`, `aether_sre_event_loop_lag_ms`, `aether_exec_spot_slippage_atr`, `aether_exec_spot_slippage_vetos_total`, `aether_cycle_skips_total{reason}`, `aether_deriv_ws_up`, `aether_deriv_ws_rtt_ms`, `aether_deriv_ws_reconnects_total`, `aether_infra_dependency_up`.

---

## 3. Dashboards Provisionados no Grafana (`localhost:3000`)

1. **`Aether | Laya System 1 - Operacao R_10 M1` (`aether_business_dashboard.json`):** banca, lucro realizado, progresso Stop-Win (`2%`), drawdown, ultima probabilidade/edge/stake, `SPOT_SLIP_VETO`, placar `WIN`/`LOSS` e `SKIP` por motivo.
2. **`Aether | Calibracao Quantitativa & TimescaleDB` (`aether_history_dashboard.json`):** series de banca e PnL, Brier Score rolling, ECE, proporcao `CALL`/`PUT` e auditoria financeira e direcional por coorte no TimescaleDB. Os painéis Prometheus de calibração exibem a última amostra da sessão observada.
3. **`Aether | SRE, GPU CUDA & OpenTelemetry` (`aether_health_observability.json`):** latencia CUDA, VRAM livre, event loop lag, RTT/status WSS e busca de traces no **Grafana Tempo**.

---

## 4. Knobs de Logging SSOT (`config/settings.json`)

| Chave | Default | Papel |
| --- | --- | --- |
| `level` | `INFO` | Nivel do logger `AETH` (`DEBUG` apenas para diagnostico) |
| `log_file` | `logs/engine.log` | Arquivo principal com rotacao |
| `quiet_channels` | `settle_enqueue`, `settle_process`, `settle_tolerance`, `settle_read`, `ws_ping`, `warmup_poll`, `execution_flow` | Canais redirecionados para `DEBUG` via `log_settle` |

Para reproduzir uma inferência, correlacionar `g`, `epoch`, `sig` e `rubric` em `LAYA_CONTEXT`. O contador `dropped` mede a perda de tokens do estado. A integridade das opções é verificada ao montar as perguntas.

Os vetos econômicos distinguem `sem_edge_kelly` de `stake_kelly_inviavel`. O log do ciclo inclui payout líquido, taxa de equilíbrio e edge. Filtros aplicados antes de cotação registram stake zero.

Correlacionar `KELLY_RECOTACAO` com `PROPOSAL`, `KELLY` e `BUY_TIMING` pelo ciclo ao auditar oscilações nas stakes cotadas.

Os eventos `SHADOW_M1` identificam propostas por fronteira, contagens de treino e teste, lacunas e resultados hipotéticos separados por modelo.

Confira `VIRTUAL_RESTORE` e `VIRTUAL_GATE` para rastrear as perdas e a vela. `RISK_STATUS` registra pico, queda em moeda e dívida de recuperação. Investigue `STOP` com persistência incompleta antes de retomar.
