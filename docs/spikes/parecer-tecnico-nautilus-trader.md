# Parecer Técnico Preliminar: NautilusTrader para `R_10` M1 (Fase 8)

- **Data:** 26/12/2026
- **Status:** `ADIADO POR DECISAO` — parecer técnico preliminar apenas; **nenhum spike real foi executado no framework NautilusTrader** e este documento não valida o framework.
- **ADR vinculante:** [ADR-006 — Adiamento do NautilusTrader](../adr/ADR-006-adiamento-nautilus-trader.md)

## Escopo Comparado (Análise Conceitual)

1. Fronteira M1 do `R_10` (60s).
2. Cotação pareada `CALL`/`PUT` com payout líquido variável.
3. Compra única e expiração fixa de 60 segundos.
4. Regra de empate como perda em ambos os lados.
5. Liquidação, reconciliação e replay determinístico.

## Custo vs Benefício Estimado

| Eixo | Motor Atual (`aether-quantum-engine`) | NautilusTrader (análise conceitual) |
| --- | --- | --- |
| Contrato Rise/Fall 60s | Nativo (`PurchaseIntent`, `UnifiedShadowRuntime`) | Exigiria adaptador customizado + modelo de instrumento binário |
| Empate perde nos dois lados | Nativo (`contract_label_from_ticks`) | Não nativo (modelo focado em posições e PnL contínuo) |
| Replay determinístico | Sob medida com eventos reais Deriv | Forte para livro contínuo, mas exigiria reescrita dos adaptadores |
| Complexidade operacional | Já integrada a Redis/Timescale/OTel | Duplicaria camadas sem ganho estatístico demonstrado |

## Nota de Integridade

O antigo script local `research/spikes/nautilus_r10_spike.py` (que retornava paridade fixa sem executar o framework) foi removido do repositório. Nenhum spike real ou simulação de paridade com o NautilusTrader existe ou está versionado até a reabertura formal após a Fase 9.
