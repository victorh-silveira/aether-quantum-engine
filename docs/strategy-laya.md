# Estrategia Continua Laya System 1 (`R_10` M5)

## 1. Visao Geral

Na versao `6.0.0` (`main`), o motor opera com inferencia continua via **Laya System 1** (`laya==0.5.5`, modelo `convaiinnovations/laya` por padrao), permitindo ajustes de rubrica, calibracao, fine-tuning ou checkpoints conforme definido no SSOT:

- **Ativo:** `R_10` (Volatility 10 Index — operacao 24/7).
- **Timeframe e Contrato:** velas fechadas **M5 (`300s`)**, contratos Rise/Fall de **5 minutos** (`duration=5`, `duration_unit="m"`).
- **Politica de SKIP Configuravel:** Todo ciclo M5 gera uma decisao `CALL` ou `PUT` pelo Laya (em caso de empate exato `P(CALL) == P(PUT)`, aplica-se desempate deterministico `ema_20 >= ema_50 -> CALL`, senao `PUT`). Em seguida, `laya.skip_policy` em `config/settings.json` (`enabled`, `min_probability`, `trend_min_probability`, `trend_min_er`, `max_probability`, `min_body_atr`, `bb_extreme_margin`, `bb_extreme_requires_counter_candle`, `block_counter_momentum`, `block_strong_counter_trend`, `max_counter_streak`, `max_same_streak`, `max_keltner_pct_b`, `low_hurst_threshold`, `max_low_hurst_body_atr`, `max_macro_opposed_streak`, `macro_opposed_spread_atr`, `lateral_max_adx_slow`, `lateral_max_er`, `min_efficiency_ratio`, `counter_trend_min_adx`, `counter_trend_min_di_diff`, `counter_trend_min_er` e eventuais novos gates) decide antes da cotacao na Deriv se o ciclo e executado ou registrado como `SKIP | ...`.

---

## 2. Vetor Completo de Indicadores e Narrativa Enviada ao Laya

Calculado em `src/domain/indicators/technical_indicators.py` sobre velas M5 fechadas (janela causal de `250` velas, periodos governados por `laya.indicators` em `config/settings.json`):

- **Tendencia e Velocidade:** `ema_5`, `ema_9`, `ema_20`, `ema_21`, `ema_50`, `ema_spread_atr`, `ema9_slope` (1 barra), `ema20_slope` (2 barras), `ema50_slope` (3 barras).
- **Momento:** `rsi_5` e `rsi_14` (suavizacao de Wilder), `macd(5,13,4)` (`macd`, `macd_signal`, `macd_hist`, `macd_hist_delta`), Full `Stochastic(8,2,3)`, `cci(10)`, `cmo(9)`, `williams_r(8)`, `roc(3)` e `roc(9)`.
- **Direcionalidade:** `adx_10`/`di_10` e `adx_14`/`di_14` com seed classico de Wilder.
- **Volatilidade e Bandas:** `atr_10`, `atr_50`, `atr_ratio`, `bollinger(20, 2.0)` (`%B`/`BBw`), `keltner(20, 1.5*ATR)` (`%B`) e flag `squeeze`.
- **Microestrutura e Estacionariedade:** `hurst(32)` via R/S sobre log-retornos, `body_atr`, `upper_wick_atr`, `lower_wick_atr`, `candle_dir`, `streak` e `session_zscore` em janela rolante causal de `48` barras (sem reset as 00:00 UTC).

Em `src/infrastructure/inference/laya_narrative.py`, os indicadores sao traduzidos para uma narrativa tecnica concisa em ingles contendo:
- **Estrutura de tendencia curta simetrica M5:** `bullish`, `bearish` ou `mixed/transition` baseada em `EMA5`/`EMA9`/`EMA20`, `ema20_slope` (zona morta `+-0.05`) e direcao da vela fechada, com posicao explicita (`price above/below/between EMA9/EMA20`).
- **Regime, momento, osciladores e volatilidade:** `ADX10/14`, `dDI10/14` (zona morta `+-2.0`), `Hurst(32)` sobre log-retornos (`>=0.56` trending, `<=0.44` mean-reverting), `MACD(5,13,4)`, `ROC3/9`, `RSI5/14`, `Stoch %K/%D`, `CCI`, `CMO`, `WR` (com sobrecompra/sobrevenda multioscilador), `BB%B/BBw`, `KC%B` + `squeeze`, `ATR` + `atr_ratio`, ultimas `8` velas fechadas (`40m` com deltas e pavios), `streak`, `body_atr`, `upper/lower_wick_atr`, `Z-Score(48)` e alertas `Cautions`.

A inferencia executa duas passadas simetricas completas (`CALL/PUT` e `PUT/CALL`, invertendo instrucoes e criterios) e usa a media exata para neutralizar vies posicional. O `max_len` e dimensionado pelo tokenizer real dentro da capacidade do encoder; respostas com `usage.truncated` ou tokens descartados sao rejeitadas como erro tecnico.

---

## 3. Dimensionamento de Stake (`kelly_selective`), Slippage e Stop-Win

Implementado em `src/domain/risk/kelly_recovery.py` e `src/infrastructure/handlers/trade_handler_proposal_quote.py`:

- Kelly bruto `f=(b*p-(1-p))/b`; aplica `risk_management.kelly.fraction` (`0.05` por padrao), limitado pelo teto base `risk_management.kelly.max_base_pct` (`0.0125` = `1.25%`) e pelo teto absoluto `5.00%`.
- Modo seletivo padrao (`kelly_selective`, `floor_enabled: false`, `recovery.enabled: true`, `min_edge: -0.08`, `min_probability: 0.54`, `trend_min_probability: 0.53`, `trend_min_er: 0.3`, `max_abs_zscore: 2.5`, `bb_extreme_margin: 0.08`, `max_keltner_pct_b: 1.08`, `max_same_streak: 3`, `lateral_max_adx_slow: 19.5`, `lateral_max_er: 0.25`, `min_efficiency_ratio: 0.22`, `counter_trend_min_adx: 25.0`, `counter_trend_min_di_diff: 10.0`, `counter_trend_min_er: 0.50`): parametros ajustaveis via SSOT conforme calibracao da estrategia.
- Guarda pre-compra (`SPOT_SLIP_VETO`): `max_adverse_spot_slippage_atr = 0.18` (configuravel via SSOT) bloqueia ordens cujo `spot` da cotacao ja se deslocou contra a direcao alem do limite em relacao a `close_t`.
- Revalidacao final na proposta WSS (`resize_laya_proposal`): sincroniza o saldo real `{"balance": 1}` e o `balance_after` da liquidacao sem travas de diferenca, enquanto o **Stop-Win** (`risk_management.params.stop_win_pct = 0.02`) e avaliado exclusivamente pelo lucro realizado da sessao (`realized_session_pnl`).

O motor utiliza `convaiinnovations/laya` como base padrao (configuravel via SSOT). Nao ha promessa de rentabilidade ou eliminacao de losses.

O adaptador compara os tokens completos da instrucao e de cada opcao com a pergunta montada pelo tokenizer, nas ordens CALL/PUT e PUT/CALL. O log identifica o estado em `sig` e as duas perguntas em `rubric`. A comparacao entre versoes usa os mesmos ciclos, com 250 velas anteriores por decisao. [Protocolo da validacao pareada](validacao-rubrica-laya.md)

A validacao prospectiva em sombra mede a calibracao com cotacoes demo e ticks. [Coleta e relatorio](validacao-rubrica-laya.md#validação-prospectiva-em-sombra)

Na rubrica direcional `5b425d1a1da12296`, CALL significa proximo fechamento acima do ultimo fechamento M5 e PUT abaixo. A narrativa prioriza spread e ADX/DI e informa mudancas entre fechamentos e extensao da faixa separadamente. [Validacao direcional](validacao-rubrica-laya.md#comparação-direcional)

No Kelly seletivo com edge positivo, `risk_management.kelly.base_pct: 0.005` determina a primeira ordem da sessao sobre o saldo disponivel, arredondado para cima ao centavo. Apos a primeira liquidacao, a stake e o maior valor entre essa base e o Kelly fracionado, limitada pelo teto base configurado e pelo teto absoluto de 5%.
