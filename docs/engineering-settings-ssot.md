# Settings SSOT (`config/settings.json`)

O arquivo `config/settings.json` e a fonte unica de verdade (SSOT) para configuracao operacional do motor continuo Laya no `R_10` M1.

## Secoes Principais

- `anchor` e `symbols`: fixados em `"R_10"` e `["R_10"]`.
- `data_handler`: `micro_granularity: 60` (M1), `ticks_limit` e `buffer_size` para warmup causal.
- `laya` fixa o checkpoint, o contexto de seis velas e a janela de 250 barras. `laya.indicators` mantém a configuração histórica de M5, aplicada a velas M1. Os períodos estão expressos em barras.
- `laya.invert_direction_demo` ativa o teste contrarian somente com `trading.mode: demo`. O ciclo registra o lado original em `LAYA_DEMO_INVERT`, troca os rotulos CALL/PUT e usa o escore remapeado nos filtros, na cotacao e no dimensionamento. Com a opcao ausente ou desativada, o lado do modelo segue diretamente para o fluxo.
- `laya.minority_margin_demo_pp` ativa somente em demo a escolha do lado minoritario quando a diferenca entre as probabilidades e maior ou igual ao limite em pontos percentuais. Mantem as probabilidades originais e registra a troca em `LAYA_DEMO_MINORITY`. Zero desativa a regra. A inversao global deve estar desativada para usar este modo.
- `laya.minority_bollinger_demo_max: 0.8612` seleciona a minoria em demo quando Bollinger %B e menor ou igual ao limite. Acima dele segue o Laya. Empates mantem o desempate do modelo. O log `LAYA_DEMO_BOLLINGER` registra ambos os lados e a probabilidade usada. Ausencia ou `null` desativa a regra. Com os dois limiares ativos, a minoria e escolhida apenas quando o %B respeita o teto e a margem e maior ou igual ao minimo. A inversao global fica desativada.
- Os períodos efetivos incluem EMA (3, 8, 15, 21, 50), RSI (4, 10), MACD (4, 10, 3), ATR (8, 34), Bollinger (16, 2 desvios), Hurst (24) e Z-score (36). Consulte `laya.indicators` para o conjunto completo.
- O carregamento inicial usa `250` velas M1 (`history_bars: 250`, `micro_history_bars: 250`) para convergencia EWM superior a `99%`, com `settlement_poll_seconds: 1.0` e `settlement_post_expiry_slack_seconds: 2.0`. Indicadores e decisao sao registrados logo apos a inferencia. O dimensionamento e registrado apos a politica ou a cotacao.
- O SSOT deixa `laya.skip_policy.enabled` desligado. O gate demo usa `laya.virtual_loss` com duas perdas consecutivas, reset na liquidação e corte de escore de 51%. A confirmação usa `min_edge: 0.0` com o limite inferior calibrado e o payout líquido cotado.
- Quando habilitado, o filtro de extremos de Bollinger usa a margem e as condições de vela contrária definidas em `laya.skip_policy`.
- `risk_management.params`: fonte unica de `duration: 1`, `duration_unit: "m"`, `stake_min: 1.0`, `min_stake_pct: 0.005`, `max_stake_pct: 0.05`, `min_payout_rate: 0.0`, `stop_win_pct: 0.02`.
- `risk_management.kelly`: `mode: "kelly_selective"`, `floor_enabled: false`, `fraction: 0.05` (multiplicador da fracao Kelly positiva) e `max_base_pct: 0.0125` (teto base de 1,25%); parametros e calibracoes ajustaveis via SSOT respeitando o teto absoluto de 5%.
- Paroli fica desligado. Recovery `loss_plus_win` está habilitado no demo operacional com stake variável e teto truncado em centavos.
- `orchestrator`: intervalos de reconciliacao, cadencia M1 (`60s`) e `execution.max_adverse_spot_slippage_atr: 0.15` (`SPOT_SLIP_VETO` pre-compra em unidades de `ATR(14)`).
- `infra` e `telemetry`: configuracao de Redis, TimescaleDB, MinIO e servidor Prometheus local.
- `trading`: `mode` (`demo` ou `real`) e `deriv_app_id` (lido em conjunto com variaveis de ambiente).

## Modos e prazo de despacho

- `laya.model_revision` fixa o checkpoint compartilhado com o replay. A identidade do modelo inclui rubrica, código de inferência, indicadores e política.
- `laya.execution_mode` assume `shadow` quando ausente. O SSOT seleciona `demo_probe`. Sem manifesto, a coleta é identificada como `demo-live`. Estudos formais exigem manifesto M1 e stake de US$ 1. Toda compra Laya exige WSS autenticado e conta demo USD verificada.
- `laya.entry_window_seconds: 15` vale desde o fechamento da vela até o despacho. A janela inclui o fechamento e exclui o marco de 15 s. O contrato solicitado dura 1 minuto.

## Sanitizacao

### Logs do motor

`logging.level` define a severidade minima no terminal. `logging.file_level` define a severidade minima gravada em disco. A configuracao padrao do projeto usa `INFO` no terminal e `TRACE` em disco.

O SSOT define `logging.log_file: null` e emite os logs no console. Ao configurar um caminho explicitamente, o logger grava o arquivo agregado e um arquivo por severidade, com rotação a partir de 5 MiB e até três cópias. `WARN` e `FATAL` são aliases de `WARNING` e `CRITICAL`.

Antes de enviar `settings.json` ao contexto do `LayaDecisionAdapter`, chaves sensiveis (`token`, `api_token`, `pat`, `secret`, `password`, `dsn`, `key`, `app_id`) sao removidas recursivamente por `sanitize_settings_context`.

As politicas do experimento partem da mesma configuracao historica. A rubrica pertence ao adaptador e tem uma versao derivada do seu conteudo. O protocolo fixa os vetos e o payout simulado antes da leitura dos resultados. [Validacao pareada](validacao-rubrica-laya.md)

A rubrica direcional compara dois fechamentos M1 consecutivos. A extensao e evidencia de contexto, expressa separadamente da tendencia e das mudancas entre fechamentos.

O dimensionamento de stake variável é exclusivo do demo operacional. Os artefatos de calibração formais identificam separadamente o período do sinal e a duração do contrato.

No perfil `demo-live` M1, `orchestrator.execution.retry_slippage_once` permite uma nova cotação no tick seguinte apenas se o score superar o equilíbrio do payout. O adaptador revalida a conta, o prazo de 15 s, o saldo, o payout, a stake e a derrapagem de 0,15 ATR antes de reservar a intenção. Um tick repetido ou ainda adverso cancela a entrada. A recotação não reenvia compras.

Em `risk_management`, `recovery.max_stake_pct=0.01` limita a ordem inteira durante a recuperação. A queda desde o pico é apenas informativa. Não há stop loss de sessão.
