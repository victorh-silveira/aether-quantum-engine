# Orchestrator e Ciclo Continuo M5 (`R_10`)

O orquestrador (`src/application/services/orchestrator/`) opera em loop continuo no `R_10` com velas M5 fechadas (`period_seconds=300`) e filtros `SKIP` opcionais configurados exclusivamente via `laya.skip_policy` em `config/settings.json`. `make app-run` verifica CUDA e inicia o motor com o modelo base `convaiinnovations/laya`.

## Fluxo de Cada Ciclo M5

1. **Liquidacao pendente:** `process_redis_settlement_queue(orch)` verifica contratos vencidos na fila ZSET.
2. **Guarda de cadencia (`trading_cycle_entry_guards.py`):** garante execucao unica por fronteira M5 fechada (`m5_boundary_epoch`) quando nao ha contrato ativo nem hibernacao por manutencao da API.
3. **Warmup (`warm_up_buffer_guard.py`):** exige minimo de 51 velas M5 fechadas no buffer para calculo causal estavel dos indicadores.
4. **Indicadores (`compute_indicators`):** calcula o pacote tecnico completo (EMAs, Wilder RSI, MACD, Stochastic, CCI, CMO, Williams %R, ROC, ADX/DI, ATR, Bollinger %B/Width, Keltner %B, Hurst 50, microestrutura e `session_zscore`).
5. **Decisao Laya (`LayaDecisionAdapter.decide`):** envia narrativa tecnica em 3 estados, velas compactas e settings sanitizados ao Laya System 1 com inferencia simetrica, retornando `CALL` ou `PUT` (desempate deterministico por `ema_20 >= ema_50`).
6. **Avaliacao `SKIP` (`evaluate_laya_skip`):** avaliada **antes** da cotacao preliminar na Deriv; quando bloqueado, registra `SKIP | ...` com stake zero e encerra o ciclo antes de enviar `proposal`.
7. **Dimensionamento (`size_kelly_recovery` / `kelly_selective`):** consulta payout preliminar, calcula Kelly fracionado (`fraction=0.15`, `max_base_pct=0.02`, `min_edge=-0.08`) sem piso forcado (`floor_enabled=false`) e com recuperacao amortizada (`recovery.enabled=true`); saldo, payout, limites e derrapagem adversa (`SPOT_SLIP_VETO <= 0.18 ATR`) sao revalidados na proposta final (`resize_laya_proposal` + `validate_adverse_spot_slippage`), sincronizando `orch.state.balance` e respeitando teto absoluto de `5%`. Uma recusa do Kelly na recotação final informa motivo, edge, payout e equilíbrio.
8. **Telemetria (`cycle_indicators_logger.py`):** imprime `INDICATORS | R_10 M5` (`TENDENCIA`, `MOMENTUM`, `DIRECAO`, `OSCILADORES`, `VOLATILIDADE`, `ESTRUTURA`), `LAYA_DECISION` e `MODELO` com 2 casas decimais.
9. **Execucao e Stop-Win:** `ExecutionManager.execute_laya_order` envia o contrato Rise/Fall de 5 minutos, reconcilia `SETTLE` com `balance_after` real e encerra graciosamente (`exit 0`) quando `realized_session_pnl >= stop_win_pct`.

## Integridade de Dados e Inferencia

- Em demo, `laya.bollinger_veto_lower_inversion_demo` registra `SKIP | motivo=minoria_inferior_vetada` quando a regra de consenso escolher `CALL` pela minoria no extremo inferior. O replay usa a mesma função de domínio para testar esse veto.

- `LAYA_SHADOW` registra no demo o lado original, o consenso após os filtros e a decisão hipotética com veto por edge negativo, usando payout líquido de referência `0.78`. O replay separa o veto por cenário de payout e as inversões `PUT->CALL` e `CALL->PUT`.
- Em `DEBUG`, `M5_TIMING` informa idade da vela, aplicação da liquidação após o fechamento quando observada, inferência e cotação preliminar. `BUY_TIMING` mede o preparo da ordem até o envio.

- O watchdog registra o motivo do ciclo ocioso e aciona a recuperação correspondente. O resultado oficial de um contrato libera apenas o bloqueio associado ao seu ID. Uma fronteira já avaliada continua deduplicada.
- Em demo, `laya.bollinger_consensus_demo_x` ativa a política candidata. O interior segue a maioria. Nos extremos, a confirmação pelo Bollinger admite a minoria a partir de 0,20 p.p. ou gera `SKIP` em conflito. O replay `tools.laya_skip_replay --bollinger-manifest` valida a proveniência e usa a mesma regra do motor.

- `StreamHandler.get_closed_candles(symbol, 300)` seleciona o buffer micro M5, ordena e deduplica epochs e exclui velas ainda abertas. O buffer diario nunca substitui o M5.
- Cada ciclo captura uma unica serie imutavel (ate 250 velas fechadas), reutilizada ate o registro da barra processada.
- `LAYA_CONTEXT` registra granularidade, quantidade, epoch, assinatura SHA-256, tokens consumidos e `dropped=0`. Respostas truncadas sao rejeitadas.
- A divida e os IDs liquidados integram o snapshot de risco; reconexao ou reconciliacao nao reaplicam resultados.

No Kelly seletivo, com piso e recuperação desligados, três propostas finais sem convergência permitem uma última cotação conservadora. A stake solicitada é o menor valor entre a solicitação anterior e o alvo recalculado. A aceitação exige preço dentro do alvo recalculado com a nova proposta e validade dentro da mesma janela M5. As verificações finais de derrapagem e intenção de compra continuam no fluxo.

A proposta preliminar consulta a base percentual quando configurada. Na primeira ordem elegível, a proposta final só aceita exatamente a base recalculada no saldo confirmado. Depois da primeira liquidação a recotação pode acompanhar o Kelly fracionado, respeitando a base.

Na inicializacao, apos preparar os workers, o motor agenda a auditoria do `profit_table` que tambem roda apos reconexao. Ela concilia compras persistidas que ficaram pendentes durante a troca de sessao.
