# Deriv API — guia rapido para agentes (Aether)

Referencia completa: [deriv-api.md](deriv-api.md). Arquitetura (WS/httpx/backpressure): [engineering-architecture-senior.md](engineering-architecture-senior.md).

Use ONLY this API. Symbol field: `underlying_symbol`.

## Surfaces

| Surface | Gateway | Auth |
| --- | --- | --- |
| Public market data | `wss://api.derivws.com/trading/v1/options/ws/public` | None |
| Authenticated trading WS | OTP URL from `POST /trading/v1/options/accounts/{accountId}/otp` | OTP in URL only |
| Bulk-purchase REST | `POST /trading/v1/options/contracts/bulk-purchase/{demo,real}` | `Deriv-App-ID` + PAT in body (never Bearer) |
| REST accounts / OTP | `https://api.derivws.com` | `Deriv-App-ID` + `Authorization: Bearer <token>` |

## Aether mapping

- Treino DL / meta / historico: sempre WSS publico.
- Execução R_10: WSS público para mercado e WSS autenticado por OTP para comprar e liquidar.
- Bulk purchase é uma operação REST explícita e usa uma única tentativa de envio.
- Liquidação: resultado oficial por contrato via proposal_open_contract ou profit_table.
- Credenciais: `AETHER_DERIV_PAT`, `AETHER_DERIV_APP_ID`.

O módulo `deriv_protocol` centraliza a validação de envelopes WSS e o orçamento de negociação e histórico. Uma coleção vazia validada representa sucesso. Erro do broker, envelope inválido e falha de transporte são tratados como falhas de consulta.

## Key rules

1. Public market data: `/ws/public` sem OTP.
2. Trading WSS: emitir OTP via REST, conectar na URL; sem auth no socket.
3. Bulk-purchase: App-ID no header + PAT no body — nunca Bearer.
4. OTP one-shot: renovar antes de cada reconnect / failover de IP.
5. Connect WSS: `max_size=4 MiB`, `ping_interval=20`, `ping_timeout=10` (defaults em `websocket_connect`; evita PayloadTooBig e half-open WSL/NAT). Ver [`engineering-python-deps.md`](engineering-python-deps.md).

O `profit_table` fornece o resultado oficial para corrigir auditorias `pending` e `inferred_rest` no TimescaleDB. O lucro pode ser obtido de `sell_price - buy_price` quando a resposta oferece ambos os precos.

Para o Rise/Fall estrito de `R_10`, a requisição usa `duration=1` e `duration_unit="m"`. O vencimento segue os horários do contrato confirmados pela Deriv. A proposta informa preço, payout e spot cotado. Para o rótulo auditado, a entrada e a saída vêm dos ticks da liquidação. A auditoria grava separadamente o período M1 da vela e a duração solicitada, e mantém compras pendentes identificadas até obter desfecho oficial. Contratos M5 e contratos encurtados históricos mantêm suas coortes.

Em sombra M1, use `proposal` autenticada em demo USD para cada lado e `ticks_history` público para medir o movimento. As propostas devem coincidir em início, spot e instante do spot. O payout público pode diferir do autenticado.

Na recotação M1, revalide a stake pelo saldo autenticado, o payout e a derrapagem. A espera pelo spot e pelo saldo consome a mesma janela de despacho. A troca de sessão consulta a carteira WSS antes de alterar o risco.
