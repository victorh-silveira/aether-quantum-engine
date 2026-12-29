# Estrategia Continua Laya System 1 (`R_10` M1)

## 1. Visao Geral

Na versao `6.0.0` (`main`), o motor opera com inferencia continua via **Laya System 1** (`laya==0.5.5`, modelo `convaiinnovations/laya` por padrao), permitindo ajustes de rubrica, calibracao, fine-tuning ou checkpoints conforme definido no SSOT:

- **Ativo:** `R_10` (Volatility 10 Index — operacao 24/7).
- **Timeframe e Contrato:** velas fechadas **M1 (`60s`)**, contratos Rise/Fall de **1 minuto** (`duration=1`, `duration_unit="m"`).
- **Politica de SKIP Configuravel:** Todo ciclo M1 gera uma decisao `CALL` ou `PUT` pelo Laya (em caso de empate exato `P(CALL) == P(PUT)`, aplica-se desempate deterministico `ema_20 >= ema_50 -> CALL`, senao `PUT`). Em seguida, `laya.skip_policy` em `config/settings.json` (`enabled`, `min_probability`, `trend_min_probability`, `trend_min_er`, `max_probability`, `min_body_atr`, `bb_extreme_margin`, `bb_extreme_requires_counter_candle`, `block_counter_momentum`, `block_strong_counter_trend`, `max_counter_streak`, `max_same_streak`, `max_keltner_pct_b`, `low_hurst_threshold`, `max_low_hurst_body_atr`, `max_macro_opposed_streak`, `macro_opposed_spread_atr`, `lateral_max_adx_slow`, `lateral_max_er`, `min_efficiency_ratio`, `counter_trend_min_adx`, `counter_trend_min_di_diff`, `counter_trend_min_er` e eventuais novos gates) decide antes da cotacao na Deriv se o ciclo e executado ou registrado como `SKIP | ...`.

---

## 2. Vetor Completo de Indicadores e Narrativa Enviada ao Laya

Calculado em `src/domain/indicators/technical_indicators.py` sobre velas M1 fechadas (janela causal de `250` velas, periodos governados por `laya.indicators` em `config/settings.json`):

As fórmulas e os períodos da configuração M5 passam a operar sobre barras M1. Entre os períodos efetivos estão EMA (3, 8, 15, 21, 50), RSI (4, 10), MACD (4, 10, 3), ATR (8, 34) e Hurst (24). O contexto combina tendência, momento, volatilidade, estrutura das velas e os deltas das seis velas fechadas mais recentes. Os nomes históricos do snapshot continuam disponíveis aos consumidores.

A inferencia executa duas passadas simetricas completas (`CALL/PUT` e `PUT/CALL`, invertendo instrucoes e criterios) e usa a media exata para neutralizar vies posicional. O `max_len` e dimensionado pelo tokenizer real dentro da capacidade do encoder; respostas com `usage.truncated` ou tokens descartados sao rejeitadas como erro tecnico.

---

## 3. Dimensionamento de Stake (`kelly_selective`), Slippage e Stop-Win

Implementado em `src/domain/risk/kelly_recovery.py` e `src/infrastructure/handlers/trade_handler_proposal_quote.py`:

- Kelly bruto `f=(b*p-(1-p))/b`; aplica `risk_management.kelly.fraction` (`0.05` por padrao), limitado pelo teto base `risk_management.kelly.max_base_pct` (`0.0125` = `1.25%`) e pelo teto absoluto `5.00%`.
- O SSOT seleciona `demo_probe`. O perfil operacional sem manifesto, `demo-live`, aplica Recovery `loss_plus_win`, gate de duas perdas virtuais consecutivas e corte de 51%. Os estudos formais de US$ 1 exigem manifesto M1. A confirmação em `kelly` exige EV estritamente positivo com o limite inferior calibrado.
- No `demo-live` M1, a proposta final exige que o escore do lado comprado supere `1 / (1 + payout_líquido)`. O escore bruto funciona como filtro operacional. O veto `breakeven_payout` mantém o gate virtual aberto para a próxima fronteira.
- Se a stake cotada superar o alvo final, o `demo-live` M1 registra `LAYA_RECOTE` e faz uma tentativa com o valor menor. A segunda proposta passa pelas mesmas verificações antes da reserva da intenção. Se a stake continuar acima do alvo, o ciclo registra `SKIP` com o motivo `dimensionamento_final`.
- Guarda pre-compra (`SPOT_SLIP_VETO`): `max_adverse_spot_slippage_atr = 0.15` (configuravel via SSOT) bloqueia ordens cujo `spot` da cotacao ja se deslocou contra a direcao alem do limite em relacao a `close_t`.
- Revalidacao final na proposta WSS (proposta do estudo): sincroniza o saldo real `{"balance": 1}` e o `balance_after` da liquidacao sem travas de diferenca, enquanto o **Stop-Win** (`risk_management.params.stop_win_pct = 0.02`) e avaliado exclusivamente pelo lucro realizado da sessao (`realized_session_pnl`).

O motor utiliza `convaiinnovations/laya` como base padrao (configuravel via SSOT). Nao ha promessa de rentabilidade ou eliminacao de losses.

O adaptador compara os tokens completos da instrucao e de cada opcao com a pergunta montada pelo tokenizer, nas ordens CALL/PUT e PUT/CALL. O log identifica o estado em `sig` e as duas perguntas em `rubric`. A comparacao entre versoes usa os mesmos ciclos, com 250 velas anteriores por decisao. [Protocolo da validacao pareada](validacao-rubrica-laya.md)

A validacao prospectiva em sombra mede a calibracao com cotacoes demo e ticks. [Coleta e relatorio](validacao-rubrica-laya.md#validação-prospectiva-em-sombra)

Na rubrica atual, CALL significa próximo fechamento M1 acima do último fechamento e PUT abaixo. O estudo anterior da rubrica `5b425d1a1da12296` pertence ao histórico M5. [Validação direcional](validacao-rubrica-laya.md#comparação-direcional)

O demo operacional valida a stake contra saldo e payout finais e o teto de 5% arredondado para baixo ao centavo. Paroli permanece desligado.

O [comparador M1](validacao-rubrica-laya.md#comparador-m1-integrado) conserva o gate 2/2 e o Recovery em carteiras isoladas. Cada score calibrado se refere ao lado emitido pelo Laya.

No perfil `demo-live` M1, `orchestrator.execution.retry_slippage_once` permite uma nova cotação no tick seguinte apenas se o score superar o equilíbrio do payout. O adaptador revalida a conta, o prazo de 15 s, o saldo, o payout, a stake e a derrapagem de 0,15 ATR antes de reservar a intenção. Um tick repetido ou ainda adverso cancela a entrada. A recotação não reenvia compras. O contexto do Laya preserva três casas decimais nos preços, corpos, pavios e variações das velas do R_10. Os logs de indicadores continuam com duas casas. Os scores direcionais não são probabilidades calibradas de vitória.

Em M1, o Recovery permanece ativo com teto de 1% do saldo por ordem de recuperação. Perdas acumuladas e queda desde o pico não interrompem compras. A base de 0,5%, o stop win de 2% e o gate 2/2 permanecem ativos.

---

## 4. Frentes Operacionais D1 (Opcoes Binarias Bolsas Reais e Forex MT5)

Com base no backtest completo de 2026 (`01/01/2026` a `29/12/2026`), o repositorio opera duas frentes D1 dedicadas com teto global de `5.00%`:

1. **Opcoes Binarias Deriv WSS (`make app-binary` / `tools/run_binary_d1.py`):** opera as 5 bolsas reais `OTC_NDX, OTC_DJI, OTC_GDAXI, OTC_N225, OTC_FTSE` em velas `D1`, sinal `Mean-Reversion |Z| > 2.0`, expiracao padrao `3d` (com fallback automatico `3d..5d` para fins de semana/feriados), trava de payout ao vivo `>= 80%` e gestao **Anti-Martingale Paroli 3x** (base `2%`, teto `5%`).
2. **Forex Deriv MT5 (`make app-forex` / `tools/run_linear.py`):** opera os 7 pares `EURUSD, USDCHF, EURGBP, CADCHF, CHFJPY, USDJPY, GBPUSD` em velas `D1`, sinal `Mean-Reversion |Z| > 2.0`, `TP = 2.0 ATR` e `SL = 1.0 ATR` (payoff `2:1`), e gestao **Anti-Martingale Paroli 3x** (base `2%`, meta diaria `10%`, teto global `5%`).
