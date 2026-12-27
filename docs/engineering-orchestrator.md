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

Em `laya.execution_mode = "shadow"`, o ciclo consulta as duas propostas pela sessão demo verificada antes do retorno de sombra, enquanto o `Observer` avalia e persiste a fronteira no `UnifiedShadowRuntime`. Os resultados vencidos vêm do canal público e nenhuma decisão de sombra é encaminhada ao executor.

No perfil `demo-live` M1, `orchestrator.execution.retry_slippage_once` permite uma nova cotação no tick seguinte apenas se o score superar o equilíbrio do payout. O adaptador revalida a conta, o prazo de 15 s, o saldo, o payout, a stake e a derrapagem de 0,15 ATR antes de reservar a intenção. Um tick repetido ou ainda adverso cancela a entrada. A recotação não reenvia compras.

## Continuidade por conta

O bootstrap identifica a conta antes de restaurar o snapshot Redis. A sessão persiste entre processos e dias UTC. O prefixo padrão é `aether:account:<conta>`. Chaves antigas sem atribuição ficam intactas e não são importadas. Antes da primeira atualização, confira os contratos e resultados da sessão antiga na conta demo. Limpar o volume Redis remove também o histórico persistido.

Para trocar a sessão, passe `AETHER_NEW_SESSION` ao `make app-run` com 1 a 64 letras ASCII, algarismos, hífens ou sublinhados. A troca exige WSS, carteira vazia, ausência de compra incerta e liquidações persistidas. Se houver pendências, retome sem a variável para conciliá-las. O comando arquiva saldo, dívida, pico, P&L e identificadores liquidados em `session:archive:<identificador>`. A nova sessão parte do saldo conciliado, com gate e dívida zerados. Mantenha os IDs liquidados para impedir reaplicação. Uma falha de gravação impede a liberação da sessão.

A observação contratual paralela usa uma coorte identificada pela conta, pelas versões do Laya, pela rubrica contratual e pela política do estudo. Depois de aguardar liquidação ou preparar o avaliador, o observador confirma novamente a sessão, a janela de 15 segundos e a idade da proposta. O relatório compara, por contrato demo conciliado, os horários e preços dos ticks virtuais e oficiais, além da direção e da stake da referência. Valores ausentes indicam falta de evidência. Um tick virtual representa a janela simulada e pode divergir do tick oficial.

Durante a observação, cada fronteira registrada pelo demo entra no relatório de paridade com seu desfecho. A compra incerta permanece pendente até a associação a um contrato, mesmo se chegar um evento posterior de ciclo sem entrada. A consulta junta as duas fontes pela fronteira de 60 segundos e preserva os ciclos sem amostra do shadow. A direção, a stake e os ticks oficiais vêm da auditoria do contrato conciliado. No replay, uma fronteira sem desfecho conhecido ou sem decisão da referência fica inconclusiva.

A referência simulada produz decisões desde a coleta inicial. O candidato calibrado continua restrito às janelas de avaliação. Se uma espera envelhecer a proposta, o observador tenta uma nova cotação dentro do prazo original. Falhas de captura e fila cheia são registradas pela fronteira para preservar o diagnóstico no replay.

O shadow aceita o início confirmado pela corretora até um segundo à frente do relógio local, dentro da janela M1. Nesse caso, a simulação usa o horário da corretora como início. O registro de lacuna inclui a classe da exceção e o nome da função de origem, sem gravar o conteúdo bruto do erro.

A auditoria do demo grava o motivo do veto junto com a fronteira M1. A referência recebe a direção operacional e os vetos da política comuns antes da cotação. Ela continua simulando o gate, o orçamento, a proposta e o dimensionamento com seu próprio estado. Diferenças nesses passos e ausências de dados continuam visíveis no replay.

A referência recebe a contagem do gate demo capturada antes da decisão da fronteira e registra a contagem simulada anterior para diagnóstico. O candidato conserva seu estado independente. Para compras conciliadas, o relatório mostra o replay com os ticks no relógio oficial junto com o desvio da janela virtual. O replay oficial usa dados disponíveis após a liquidação.

A cotação do shadow ocorre depois da liquidação anterior e da preparação do painel. A leitura dos ticks anteriores pode ocorrer enquanto a liquidação está pendente. A recotação continua dentro do prazo original e registra `ShadowQuoteExpiredError` se o segundo par também estiver defasado. O replay mantém o motivo do veto da referência e os filtros que rejeitaram cada lado, incluindo corte de score, payout e derrapagem.

A referência de stake variável usa o saldo, a perda pendente do Recovery e a condição inicial capturados do demo na fronteira. O candidato e a referência de stake fixa conservam seus insumos próprios. A auditoria mantém a stake simulada separada da stake oficial e, quando o contrato for conciliado, reconstrói o P&L com os ticks, preço e payout oficiais.

A inferência em sombra e a leitura dos ticks anteriores compartilham o prazo da fronteira e são iniciadas em paralelo. Após a preparação, uma resposta de cotação inválida pode acionar uma segunda consulta de leitura dentro do mesmo prazo. O diagnóstico da falha final guarda um código de cotação quando disponível. O replay mantém contratos oficiais conciliados mesmo nas fronteiras sem amostra do shadow.

A resposta do Laya deve trazer scores numéricos para CALL e PUT. Booleanos invalidam o sinal. O comparador oficial exige preços positivos e finitos, tick de entrada a partir da fronteira M1 e tick de saída posterior ao de entrada.

As duas passadas do Laya recebem o mesmo contexto fechado. A inversão da ordem CALL e PUT preserva os critérios de cada lado e inverte a ordem tanto na instrução quanto na lista de opções. Aplicar a inversão duas vezes restaura a rubrica original. A agregação associa os scores aos nomes dos lados.

Cada janela confirmatória informa fronteiras esperadas, ausentes e registradas sem par, além dos desfechos do demo, causas conhecidas de lacuna e latência das capturas pareadas. Uma janela posterior não completa artificialmente o encerramento da anterior. Quando a espera por uma liquidação ultrapassar a janela de entrada, o shadow deixa de cotar nessa fronteira e a liquidação iniciada segue até concluir.

Quando há liquidação do shadow pendente, o observador pode adiantar a leitura do par de propostas. Somente após a liquidação e a preparação ele valida a idade do par e abre a simulação. Se o par envelhecer, refaz a leitura dentro da janela original. Uma consulta pendente é recolhida ao abandonar a fronteira.

O formatador do Aether repete horário, severidade e contexto `[ciclo|símbolo|t=trace]` nas linhas de continuação. No terminal, cada linha tem até 120 caracteres. Campos de correlação indisponíveis aparecem com hífen. Nos arquivos, eventos JSON preservam seu payload na mesma linha para leitura automatizada.

O sinal enviado à fila do Shadow carrega o trace do ciclo que o originou. O worker usa esse trace no prefixo de cada evento, inclusive durante a liquidação assíncrona. As continuações no terminal não carregam separadores soltos, e o log de autenticação não expõe o identificador da conta.
