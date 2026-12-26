# Estudo de Viabilidade: NautilusTrader para `R_10` M1 (Fase 8)

Data: 26/12/2026
Status: Parecer tecnico (spike isolado, sem migracao)

## Escopo Avaliado

1. Fronteira M1 do `R_10` (60s).
2. Cotacao pareada `CALL`/`PUT` com payout liquido variavel.
3. Compra simulada e expiracao fixa de 60 segundos.
4. Regra de empate como perda em ambos os lados.
5. Liquidacao, reconciliacao e replay deterministico.

## Custo vs Beneficio

| Eixo | Motor Atual (`aether-quantum-engine`) | NautilusTrader (estimado) |
| --- | --- | --- |
| Contrato Rise/Fall 60s | Nativo (`PurchaseIntent`, `contract_shadow`) | Exige adaptador customizado + modelo de instrumento binario |
| Empate perde nos dois lados | Nativo (`contract_label_from_ticks`) | Nao nativo (focado em posicoes/PnL continuo) |
| Replay deterministico | Sob medida com eventos reais Deriv | Forte, mas exige reescrita dos adaptadores |
| Complexidade operacional | Ja integrada a Redis/Timescale/OTel | Duplica camadas durante transicao |

## Decisao Recomendada

**Nao migrar agora.** Manter o motor proprio orientado a eventos em Python/`asyncio` ate que exista evidencia estatistica fora da amostra de edge positivo no `R_10`. Reavaliar apenas se o escopo evoluir para multiplos ativos/mercados de livro de ofertas continuo.
