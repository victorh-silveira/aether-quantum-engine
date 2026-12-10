# Settings SSOT (`config/settings.json`)

O arquivo `config/settings.json` e a fonte unica de verdade (SSOT) para configuracao operacional do motor continuo Laya no `R_10` M5.

## Secoes Principais

- `anchor` e `symbols`: fixados em `"R_10"` e `["R_10"]`.
- `data_handler`: `micro_granularity: 300` (M5), `ticks_limit` e `buffer_size` para warmup causal.
- `laya`: `model_id: "convaiinnovations/laya"`, `device: "auto"`, `context_candles: 8`, `indicators` (SSOT multiescala M5 com `bars_window: 250`, `EMA 5/9/20/21/50`, `MACD 5/13/4`, `RSI 5/14`, `Stoch 8/2/3`, `CCI 10`, `CMO 9`, `WR 8`, `ROC 3/9`, `ADX 10/14`, `ATR 10/50`, `KC 1.5*ATR`, `Hurst 32`, `Z-Score 48`, `ER 10`, `CLV`, `ema20_dist_atr`), `skip_policy` (`enabled`, `min_probability`, `trend_min_probability`, `trend_min_er`, `max_probability`, `min_body_atr`, `bb_extreme_margin`, `bb_extreme_requires_counter_candle`, `max_counter_body_atr`, `max_counter_wick_atr`, `counter_wick_bb_margin`, `max_entry_delay_seconds: 15`, `block_counter_momentum`, `block_strong_counter_trend`, `max_counter_streak`, `max_same_streak`, `max_keltner_pct_b`, `low_hurst_threshold`, `max_low_hurst_body_atr`, `max_macro_opposed_streak`, `macro_opposed_spread_atr`, `lateral_max_adx_slow`, `lateral_max_er`, `min_efficiency_ratio`, `counter_trend_min_adx`, `counter_trend_min_di_diff`, `counter_trend_min_er`).
- `laya.invert_direction_demo` ativa o teste contrarian somente com `trading.mode: demo`. O ciclo registra o lado original em `LAYA_DEMO_INVERT`, troca os rotulos CALL/PUT e usa o escore remapeado nos filtros, na cotacao e no dimensionamento. Com a opcao ausente ou desativada, o lado do modelo segue diretamente para o fluxo.
- `laya.minority_margin_demo_pp` ativa somente em demo a escolha do lado minoritario quando a diferenca entre as probabilidades e maior ou igual ao limite em pontos percentuais. Mantem as probabilidades originais e registra a troca em `LAYA_DEMO_MINORITY`. Zero desativa a regra. A inversao global deve estar desativada para usar este modo.
- `laya.minority_bollinger_demo_max: 0.8612` seleciona a minoria em demo quando Bollinger %B e menor ou igual ao limite. Acima dele segue o Laya. Empates mantem o desempate do modelo. O log `LAYA_DEMO_BOLLINGER` registra ambos os lados e a probabilidade usada. Ausencia ou `null` desativa a regra. Com os dois limiares ativos, a minoria e escolhida apenas quando o %B respeita o teto e a margem e maior ou igual ao minimo. A inversao global fica desativada.
- O pacote M5 usa `laya.indicators` como SSOT: EMA(5, 9, 20, 21, 50), RSI(5, 14), MACD(5, 13, 4), Full Stochastic(8, 2, 3), CCI(10), CMO(9), Williams %R(8), ROC(3, 9), ADX/DI(10, 14) com seed Wilder, ATR(10, 50), Bollinger(20, 2 desvios), Keltner(EMA20, +-1.5 ATR10) + Squeeze e Hurst(32) sobre log-retornos. O mesmo calculo inclui estrutura da vela, sequencia direcional e Z-score rolante causal de 48 barras (sem reset a meia-noite UTC).
- O carregamento inicial usa `250` velas M5 (`history_bars: 250`, `micro_history_bars: 250`) para convergencia EWM superior a `99%`, com `settlement_poll_seconds: 1.0` e `settlement_post_expiry_slack_seconds: 2.0`. Indicadores e decisao sao registrados logo apos a inferencia. O dimensionamento e registrado apos a politica ou a cotacao.
- `laya.skip_policy.enabled: true` com corte dinamico por regime (`min_probability: 0.54` neutro, `trend_min_probability: 0.53` com `trend_min_er: 0.3`), guardrails anti-exaustao (`max_abs_zscore: 2.5`, `bb_extreme_margin: 0.08`, `max_keltner_pct_b: 1.08`, `max_same_streak: 3`), `min_efficiency_ratio: 0.22`, `lateral_max_adx_slow: 19.5`, `lateral_max_er: 0.25`, `counter_trend_min_adx: 25.0`, `counter_trend_min_di_diff: 10.0`, `counter_trend_min_er: 0.5` e `risk_management.kelly.min_edge: -0.08` filtram ruido, extremos esticados e contra-tendencia forte.
- Com `bb_extreme_margin: 0.08` e `bb_extreme_requires_counter_candle: true`, vetam-se PUT com `BB%B <= 0,08` se a ultima vela fechada subiu, ou CALL com `BB%B >= 0,92` se ela caiu (`extremo_banda`), liberando continuacoes a favor da tendencia. Sem a exigencia de vela contraria, o filtro de extremos veta ambos os lados na borda.
- `risk_management.params`: fonte unica de `duration: 5`, `duration_unit: "m"`, `stake_min: 1.0`, `min_stake_pct: 0.01`, `max_stake_pct: 0.05`, `min_payout_rate: 0.75`, `stop_win_pct: 0.02`.
- `risk_management.kelly`: `mode: "kelly_selective"`, `floor_enabled: false`, `fraction: 0.05` (multiplicador da fracao Kelly positiva) e `max_base_pct: 0.0125` (teto base de 1,25%); parametros e calibracoes ajustaveis via SSOT respeitando o teto absoluto de 5%.
- `risk_management.recovery`: `enabled: true`, `method: "payout_amortization"`, `reference_commit: "460c4f41"`.
- `orchestrator`: intervalos de reconciliacao, cadencia M5 (`300s`) e `execution.max_adverse_spot_slippage_atr: 0.18` (`SPOT_SLIP_VETO` pre-compra em unidades de `ATR(14)`).
- `infra` e `telemetry`: configuracao de Redis, TimescaleDB, MinIO e servidor Prometheus local.
- `trading`: `mode` (`demo` ou `real`) e `deriv_app_id` (lido em conjunto com variaveis de ambiente).

## Sanitizacao

### Logs do motor

`logging.level` define a severidade minima no terminal. `logging.file_level` define a severidade minima gravada em disco. A configuracao padrao do projeto usa `INFO` no terminal e `TRACE` em disco.

`logs/engine.log` reune os eventos em ordem cronologica. `logs/engine.trace.log`, `logs/engine.debug.log`, `logs/engine.info.log`, `logs/engine.warn.log`, `logs/engine.error.log` e `logs/engine.critical.log` recebem somente a severidade correspondente. Cada arquivo gira a partir de 5 MiB, com ate tres copias de historico. `WARN` e `FATAL` sao aliases de `WARNING` e `CRITICAL`.

Antes de enviar `settings.json` ao contexto do `LayaDecisionAdapter`, chaves sensiveis (`token`, `api_token`, `pat`, `secret`, `password`, `dsn`, `key`, `app_id`) sao removidas recursivamente por `sanitize_settings_context`.

As politicas do experimento partem da mesma configuracao historica. A rubrica pertence ao adaptador e tem uma versao derivada do seu conteudo. O protocolo fixa os vetos e o payout simulado antes da leitura dos resultados. [Validacao pareada](validacao-rubrica-laya.md)

A rubrica direcional compara dois fechamentos M5 consecutivos. A extensao e evidencia de contexto, expressa separadamente da tendencia e das mudancas entre fechamentos.

No Kelly seletivo com edge positivo, `risk_management.kelly.base_pct: 0.005` determina a primeira ordem da sessao sobre o saldo disponivel, arredondado para cima ao centavo. Apos a primeira liquidacao, a stake e o maior valor entre essa base e o Kelly fracionado, limitada pelo teto de 1,25% da banca e pelo teto absoluto de 5%. O padrao em configuracoes legadas sem a chave e zero.
