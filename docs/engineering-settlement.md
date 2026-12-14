# Settlement e fila Redis

Liquidacao assincrona pos-contrato. Codigo: `orchestrator/settlement_*`, `settlement_queue_ops.py`, `post_settlement_*`.

## Fluxo

1. Ordem preenchida → contrato enfileirado
2. Worker polla Redis ate expiry + tolerancia
3. Resolve P&L via stream / `profit_table` se estagnado
4. Atualiza risco (`pending_loss`, linear) e limpa estado
5. `post_settlement` libera proximo ciclo

## Reconexão do broker

O motor usa um WebSocket público para mercado e um WebSocket PAT/OTP para negociação e liquidação. Quando o broker fecha a conexão com código 1001, o watchdog recupera o canal afetado. O canal público recarrega o histórico e as inscrições de mercado. O autenticado emite um OTP novo e reinscreve transações e contratos conhecidos. A entrada exige os dois canais ativos, 51 velas M5 fechadas consecutivas e a cotação emitida pela sessão autenticada vigente.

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
- Um resultado incerto conserva a reserva após reinício. Passados 900 s, uma tentativa bloqueada consulta `portfolio` e `profit_table` e registra IDs encontrados pelo `proposal_id`. A revisão do contrato e do estado local é necessária para liberar a conta.
- Fila SSOT = Redis **ZSET** `settlement:queue:priority` — **proibido** substituir por Redis Streams, listas ou outro tipo sem mandato explícito + migração testada
- Um consumidor sem o contrato registrado localmente preserva o item no ZSET para a instancia responsavel; somente o dono confirma e remove a liquidacao.
- Nao apagar a fila Redis “para destravar” sem auditar contratos abertos
- Caps e pending continuam soberanos apos WIN operacional parcial
- Redis: AOF everysec + `maxmemory-policy noeviction` (sem drop silencioso de contratos)

Use as skills globais `python-pro` e `systematic-debugging`. Doutrina CloudOps: [`engineering-devops-cloudops-senior.md`](engineering-devops-cloudops-senior.md).

Na inicializacao e apos reconexao, a auditoria consulta o `profit_table` para retificar compras `pending` e resultados `inferred_rest` do mesmo modo de conta. A correcao atualiza a linha por `contract_id` e preserva a precedencia da liquidacao `broker`. O P&L da sessao corrente permanece contabilizado pelo fluxo de settlement.
