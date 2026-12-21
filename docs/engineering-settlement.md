# Settlement e fila Redis

Liquidacao assincrona pos-contrato. Codigo: `orchestrator/settlement_*`, `settlement_queue_ops.py`, `post_settlement_*`.

## Fluxo

1. Ordem preenchida → contrato enfileirado
2. Worker polla Redis ate expiry + tolerancia
3. Resolve P&L via stream / `profit_table` se estagnado
4. Atualiza a perda pendente, o pico e o resultado por conta e persiste a liquidação.
5. Após confirmar a gravação, libera a avaliação do próximo ciclo.

## Reconexão do broker

O motor usa um WebSocket público para mercado e um WebSocket PAT/OTP para negociação e liquidação. Quando o broker fecha a conexão com código 1001, o watchdog recupera o canal afetado. O canal público recarrega o histórico e as inscrições de mercado. O autenticado emite um OTP novo e reinscreve transações e contratos conhecidos. A entrada exige os dois canais ativos, 51 velas M1 fechadas consecutivas e a cotação emitida pela sessão autenticada vigente.

A reconciliação consulta o portfólio e o resultado definitivo dos contratos. Se um contrato conhecido desaparecer do portfólio e o resultado ainda estiver ausente, o motor mantém a pendência e a auditoria tenta novamente. O timeout do acompanhamento não remove os contratos ativos.

O resultado vem de `proposal_open_contract` ou `profit_table`, pelo ID do contrato. Consultas concorrentes compartilham o trabalho em andamento. Durante a recuperação, o handshake preserva a banca local. Registros históricos `inferred_rest` são comparados com o P&L oficial para auditoria.

O acompanhamento consulta o contrato a cada três segundos na configuração operacional. Um limite local de chamadas adia a próxima tentativa e preserva a sessão autenticada e a pendência do contrato.

Cada canal registra a queda, um resumo por minuto enquanto houver novas tentativas e a recuperação. Os detalhes por IP ficam em `DEBUG`.

O comando `python -m tools.deriv_connection_probe` verifica o histórico público, abre duas sessões autenticadas demo com OTP novo e troca cada canal enquanto o outro permanece ativo. O probe usa somente consultas.

O endpoint `/metrics` expõe por canal o estado da conexão, o total de conexões estabelecidas, a latência da última resposta e a quantidade de requisições pendentes.

## Chaves Redis relevantes

| Chave | Uso |
|-------|-----|
| `settlement:queue:priority` | ZSET da fila (score = contract_id) |
| `state:risk:skipped_cycles_counter` | starvation / quality skips |
| `recovery:skip_counter` | contador recovery (limpo pos-ciclo) |
| `session:current:dlambert_unit` | unidade soft recovery |
| `session:current:consecutive_losses_linear` | linear losses |
| `session:current:*` (start balance / target) | alvo de sessao |

Poll minimo da fila: **~2 s** (`settlement_queue_ops`). Tolerancia pos-expiry: settings **600 s** (`settlement_tolerance_window_seconds`; `doctrine_invariants` exige **600**).

## Sintomas

| Log / sintoma | Acao |
|---------------|------|
| Liquidacao estagnada; aguardando profit_table | reconciliar; nao reiniciar a torto e a direito |
| orphans / janela tolerancia | `SETTLE:` — estado reconciliado e OK |
| Spam SETTLE no terminal | `SettlementSpamFilter` / dedupe — nao remover filtro |

## Invariantes

- Enqueue idempotente por `contract_id`
- Atualizacoes ainda abertas nao entram na fila local. Stream, `profit_table` e reconexao compartilham lock por orquestrador e um registro de IDs ja liquidados; saldo, aprendizado e risco sao aplicados uma vez por contrato.
- A compra confirmada entra em `active_contracts` e no risco antes da inscricao de liquidacao. A reconciliação por `profit_table` nao remove o contrato antes de chamar o processador comum.
- Antes do envio de `buy`, o motor reserva a compra com `SET NX` em `aether:deriv:purchase-intent:<conta>`. Uma recusa explícita libera a reserva. Uma compra confirmada libera a reserva após persistir o contrato e marcar a vela como executada.
- Um resultado incerto conserva a reserva após reinício. A partir de 15 s, a recuperação consulta `portfolio` e `profit_table`. Contrato ativo ou associação ambígua mantém a reserva. Para o estudo Laya, a liberação por ausência nos dois retornos exige ao menos 330 s. Um contrato identificado e liquidado libera a conta após a persistência do saldo, do risco e da atribuição de auditoria.
- Fila SSOT = Redis **ZSET** `settlement:queue:priority` — **proibido** substituir por Redis Streams, listas ou outro tipo sem mandato explícito + migração testada
- Um consumidor sem o contrato registrado localmente preserva o item no ZSET para a instancia responsavel; somente o dono confirma e remove a liquidacao.
- Nao apagar a fila Redis “para destravar” sem auditar contratos abertos
- Caps e pending continuam soberanos apos WIN operacional parcial
- Redis: AOF everysec + `maxmemory-policy noeviction` (sem drop silencioso de contratos)

Use as skills globais `python-pro` e `systematic-debugging`. Doutrina CloudOps: [`engineering-devops-cloudops-senior.md`](engineering-devops-cloudops-senior.md).

Na inicializacao e apos reconexao, a auditoria consulta o `profit_table` para retificar compras `pending` e resultados `inferred_rest` do mesmo modo de conta. A correcao atualiza a linha por `contract_id` e preserva a precedencia da liquidacao `broker`. O P&L da sessao corrente permanece contabilizado pelo fluxo de settlement.

## Rótulos contratuais do Laya

O Rise/Fall estrito de `R_10` tem duração de um minuto a partir do início informado pela Deriv. Uma compra depois da fronteira M1 pode vencer depois da fronteira seguinte. A liberação de uma nova entrada exige a conciliação do contrato e a confirmação da persistência de saldo e risco dentro da janela de entrada da nova vela.

A migração `012_laya_contract_labels.sql` registra a identidade da vela, o modelo, os escores brutos CALL e PUT e, quando disponível, a probabilidade de vitória do lado comprado com seu limite inferior e o ID do calibrador. A migração `013_laya_m1_contract_audit.sql` acrescenta `laya_signal_period_seconds` e `laya_contract_duration_seconds`. Em `contract_label_audit`, `signal_win` compara fechamentos consecutivos do período do sinal e `strict_win` compara os ticks do contrato conciliado quando o resultado coincide com o PnL oficial. Os proxies de ticks com propostas ficam nos relatórios em sombra.

A coorte `m1` exige sinal M1, duração solicitada de 60 segundos e duração de 60 segundos confirmada pela Deriv. As colunas `m5_*` e as coortes `m5` e `legado_encurtado` preservam a leitura do histórico. Um contrato histórico encurtado de 60 segundos continua em `legado_encurtado`.

O Brier bruto usa o escore explícito do lado comprado. O Brier calibrado usa a probabilidade desse lado e exige o ID do calibrador. O empate estrito vale derrota em ambos os lados. Reembolsos mantêm o P&L oficial e ficam fora do Brier. Compras pendentes atribuídas aparecem com o rótulo indisponível, e linhas legadas sem escores preservam as métricas correspondentes nulas.

As carteiras do comparador M1 são independentes da liquidação financeira. Um desfecho por ticks em sombra nunca altera o saldo da conta, o Recovery operacional ou os contratos conciliados.

Ao encerrar, retente os snapshots pendentes antes de desconectar o Redis. Na retomada, restaure o pico, o gate M1, os contratos ativos e a dívida da conta. A reserva de compra incerta continua em `aether:deriv:purchase-intent:<conta>` mesmo durante a troca de sessão.
