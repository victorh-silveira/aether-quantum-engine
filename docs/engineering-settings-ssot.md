# Settings SSOT (`config/settings.json`)

O arquivo `config/settings.json` e a fonte unica de verdade (SSOT) para configuracao operacional do motor continuo Laya no `R_10` M5.

## Secoes Principais

- `anchor` e `symbols`: fixados em `"R_10"` e `["R_10"]`.
- `stream`: `micro_granularity: 300` (M5), `ticks_limit` e `buffer_size` para warmup causal.
- `laya`: `model_id: "convaiinnovations/laya"`, `device: "auto"`, `context_candles: 6`, `approved_checkpoint` (ativado por padrao com o caminho promovido, exigindo `approval.json` valido; caminho vazio faz fallback para o modelo base), `skip_policy` (`enabled`, `min_probability`, `min_body_atr`, `bb_extreme_margin`, `bb_extreme_requires_counter_candle`, `block_counter_momentum`, `block_strong_counter_trend`, `max_counter_streak`).
- `laya.invert_direction_demo` ativa o teste contrarian somente com `trading.mode: demo`. O ciclo registra o lado original em `LAYA_DEMO_INVERT`, troca os rótulos CALL/PUT e usa o escore remapeado nos filtros, na cotação e no dimensionamento. Com a opção ausente ou desativada, o lado do modelo segue diretamente para o fluxo.
- `laya.minority_margin_demo_pp` ativa somente em demo a escolha do lado minoritário quando a diferença entre as probabilidades é maior ou igual ao limite em pontos percentuais. Mantém as probabilidades originais e registra a troca em `LAYA_DEMO_MINORITY`. Zero desativa a regra. A inversão global deve estar desativada para usar este modo.
- `laya.minority_bollinger_demo_max: 0.8612` seleciona a minoria em demo quando Bollinger %B é menor ou igual ao limite. Acima dele segue o Laya. Empates mantêm o desempate do modelo. O log `LAYA_DEMO_BOLLINGER` registra ambos os lados e a probabilidade usada. Ausência ou `null` desativa a regra. Com os dois limiares ativos, a minoria é escolhida apenas quando o %B respeita o teto e a margem é maior ou igual ao mínimo. A inversão global fica desativada.
- O pacote M5 usa EMA(9, 20, 21, 50), RSI(7, 14), MACD(12, 26, 9), estocástico(14, 3), CCI/CMO/Williams %R/ROC(14), ADX e DI(14, 20), ATR(14, 50), Bollinger(20, 2 desvios), Keltner(EMA20, ±2 ATR14) e Hurst(14). O mesmo cálculo inclui estrutura da vela, sequência direcional e z-score da sessão UTC sobre as velas disponíveis na janela causal.
- O carregamento inicial pede 121 velas para poder usar até 120 velas fechadas mesmo quando o histórico traz também a vela corrente. Indicadores e decisão são registrados logo após a inferência. O dimensionamento é registrado após a política ou a cotação.
- Em demo, `bb_extreme_margin: 0.10` e `bb_extreme_requires_counter_candle: true` vetam PUT com BB%B de até 0,10 se a última vela fechada subiu, ou CALL com BB%B de pelo menos 0,90 se ela caiu. O motivo permanece `extremo_banda`. Sem a exigência de vela contrária, o filtro de extremos conserva o comportamento original.
- `risk_management.params`: fonte unica de `duration: 5`, `duration_unit: "m"`, `stake_min: 1.0`, `min_stake_pct: 0.01`, `max_stake_pct: 0.02`, `stop_win_pct: 0.02`.
- `risk_management.kelly`: `fraction: 0.05` (multiplicador da fracao Kelly positiva) e `max_base_pct: 0.0125` (teto base de 1,25% sem `RECOVERY`); nao fabricar probabilidade minima.
- `risk_management.recovery`: `enabled: true`, `method: "payout_amortization"`, `reference_commit: "460c4f41"`. Amortizacao da perda pendente pelo payout efetivamente cotado, sem duplicar a stake por loss.
- `orchestrator`: `engine_mode: "execute"`, intervalos de reconciliacao e cadencia M5 sem bloqueios ou vetos de horario/regime/stop-win.
- `infra` e `telemetry`: configuracao de Redis, TimescaleDB, MinIO e servidor Prometheus local.
- `trading`: `mode` (`demo` ou `real`) e `deriv_app_id` (lido em conjunto com variaveis de ambiente).

## Sanitizacao

### Logs do motor

`logging.level` define a severidade mínima no terminal. `logging.file_level` define a severidade mínima gravada em disco. A configuração padrão do projeto usa `INFO` no terminal e `TRACE` em disco.

`logs/engine.log` reúne os eventos em ordem cronológica. `logs/engine.trace.log`, `logs/engine.debug.log`, `logs/engine.info.log`, `logs/engine.warn.log`, `logs/engine.error.log` e `logs/engine.critical.log` recebem somente a severidade correspondente. Cada arquivo gira a partir de 5 MiB, com até três cópias de histórico. `WARN` e `FATAL` são aliases de `WARNING` e `CRITICAL`.

Antes de enviar `settings.json` ao contexto do `LayaDecisionAdapter`, chaves sensiveis (`token`, `api_token`, `pat`, `secret`, `password`, `dsn`, `key`, `app_id`) sao removidas recursivamente por `sanitize_settings_context`.
