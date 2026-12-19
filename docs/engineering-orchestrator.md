# Orchestrator e Ciclo Continuo M1 (`R_10`)

O orquestrador (`src/application/services/orchestrator/`) opera em loop continuo no `R_10` com velas M1 fechadas (`period_seconds=60`) e filtros `SKIP` opcionais configurados exclusivamente via `laya.skip_policy` em `config/settings.json`. `make app-run` verifica CUDA e inicia o motor com o modelo base `convaiinnovations/laya`.

## Fluxo de Cada Ciclo M1

1. **Liquidacao pendente:** `process_redis_settlement_queue(orch)` verifica contratos vencidos na fila ZSET.
2. **Guarda de cadencia (`trading_cycle_entry_guards.py`):** garante execucao unica por fronteira M1 fechada (`fronteira do ciclo`) quando nao ha contrato ativo nem hibernacao por manutencao da API.
3. **Warmup (`warm_up_buffer_guard.py`):** exige minimo de 51 velas M1 fechadas no buffer para calculo causal estavel dos indicadores.
4. **Indicadores.** `compute_indicators` usa as velas fechadas do ciclo M1 com os períodos e fórmulas preservados em `laya.indicators`.
5. **Decisao Laya (`LayaDecisionAdapter.decide`):** envia narrativa tecnica em 3 estados, velas compactas e settings sanitizados ao Laya System 1 com inferencia simetrica, retornando `CALL` ou `PUT` (desempate deterministico por `ema_20 >= ema_50`).
6. **Avaliacao `SKIP` (`evaluate_laya_skip`):** avaliada **antes** da cotacao preliminar na Deriv; quando bloqueado, registra `SKIP | ...` com stake zero e encerra o ciclo antes de enviar `proposal`.
7. **Proteção econômica.** Em `demo-live`, o gate de duas perdas virtuais, o corte de 51% e o Recovery `loss_plus_win` operam em conta demo USD via WSS. Os estudos formais usam stake de US$ 1 e manifesto M1. Na confirmação, o limite inferior calibrado do lado emitido precisa produzir EV positivo na proposta final.
8. **Telemetria (`cycle_indicators_logger.py`):** imprime `INDICATORS | R_10 M1` (`TENDENCIA`, `MOMENTUM`, `DIRECAO`, `OSCILADORES`, `VOLATILIDADE`, `ESTRUTURA`), `LAYA_DECISION` e `MODELO` com 2 casas decimais.
9. **Execucao e Stop-Win:** `ExecutionManager.execute_laya_order` envia o contrato Rise/Fall de 1 minuto, reconcilia `SETTLE` com `balance_after` real e encerra graciosamente (`exit 0`) quando `realized_session_pnl >= stop_win_pct`.

## Integridade de Dados e Inferencia

- Em demo, `laya.bollinger_veto_lower_inversion_demo` registra `SKIP | motivo=minoria_inferior_vetada` quando a regra de consenso escolher `CALL` pela minoria no extremo inferior. O replay usa a mesma função de domínio para testar esse veto.

- `LAYA_SHADOW` registra no demo o lado original, o consenso após os filtros e a decisão hipotética com veto por edge negativo, usando payout líquido de referência `0.78`. O replay separa o veto por cenário de payout e as inversões `PUT->CALL` e `CALL->PUT`.
- Em `DEBUG`, `M1_TIMING` informa idade da vela, aplicação da liquidação após o fechamento quando observada, inferência e cotação preliminar. `BUY_TIMING` mede o preparo da ordem até o envio.

- O watchdog registra o motivo do ciclo ocioso e aciona a recuperação correspondente. O resultado oficial de um contrato libera apenas o bloqueio associado ao seu ID. Uma fronteira já avaliada continua deduplicada.
- Em demo, `laya.bollinger_consensus_demo_x` ativa a política candidata. O interior segue a maioria. Nos extremos, a confirmação pelo Bollinger admite a minoria a partir de 0,20 p.p. ou gera `SKIP` em conflito.

- `StreamHandler.get_closed_candles(symbol, 60)` seleciona o buffer micro M1, ordena e deduplica epochs e exclui velas ainda abertas. O buffer diario nunca substitui o M1.
- Cada ciclo captura uma unica serie imutavel (ate 250 velas fechadas), reutilizada ate o registro da barra processada.
- `LAYA_CONTEXT` registra granularidade, quantidade, epoch, assinatura SHA-256, tokens consumidos e `dropped=0`. Respostas truncadas sao rejeitadas.
- A divida e os IDs liquidados integram o snapshot de risco; reconexao ou reconciliacao nao reaplicam resultados.

A janela de despacho é de 15 s após o fechamento M1. Um contrato fixo de um minuto pode avançar sobre a fronteira seguinte. O próximo ciclo depende da conciliação e da persistência de saldo e risco. Se essas etapas terminarem dentro da janela, tenta-se a mesma fronteira uma vez. A partir dos 15 s, o ciclo é vetado e aguarda a próxima fronteira.

A proposta preliminar consulta a base percentual quando configurada. A proposta final revalida saldo, payout e stake. A ordem respeita o alvo recalculado e o teto de 5% truncado ao centavo. A decisão virtual pendente usa a próxima vela M1 exata e sua transição é persistida com o marcador da fronteira.

Na inicializacao, apos preparar os workers, o motor agenda a auditoria do `profit_table` que tambem roda apos reconexao. Ela concilia compras persistidas que ficaram pendentes durante a troca de sessao.

Em `--shadow-m1`, o ciclo consulta as duas propostas pela sessão demo verificada antes do retorno de sombra. Os resultados vencidos vêm do canal público. O painel separado nunca encaminha a decisão ao executor.

No perfil `demo-live` M1, `orchestrator.execution.retry_slippage_once` permite uma nova cotação no tick seguinte apenas se o score superar o equilíbrio do payout. O adaptador revalida a conta, o prazo de 15 s, o saldo, o payout, a stake e a derrapagem de 0,15 ATR antes de reservar a intenção. Um tick repetido ou ainda adverso cancela a entrada. A recotação não reenvia compras.
