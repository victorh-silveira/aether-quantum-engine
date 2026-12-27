# ADR-006 — Adiamento do NautilusTrader (Fase 8)

- **Status da Fase 8 (`F8.1`–`F8.4`):** `ADIADO POR DECISAO` (não conforme / spike real não executado)
- **Data da decisão:** 26/12/2026
- **Parecer de apoio:** [Parecer Técnico Preliminar](../spikes/parecer-tecnico-nautilus-trader.md)

## Contexto

A arquitetura quantitativa previu avaliar o framework NautilusTrader em um spike real para contratos Rise/Fall de 1 minuto no `R_10`. Até a presente data, apenas um parecer conceitual e uma simulação local sem o framework existiam no repositório.

## Decisão

1. **Adiar** a execução do spike real e qualquer adoção ou migração para o NautilusTrader até depois da conclusão da confirmação prospectiva da **Fase 9** (coleta `28d + 28d`).
2. **Proibição de migração parcial:** nenhuma dependência de `nautilus_trader` ou adaptador parcial pode ser introduzida em `src/` ou `requirements*.txt` sem spike real prévio e paridade medida de eventos, empates, payouts e liquidação.
3. **Classificação honesta:** a Fase 8 permanece explicitamente marcada como **ADIADO POR DECISÃO**, e não como concluída ou validada.

## Motivo

- Ainda não há demonstração estatística fora da amostra de edge econômico positivo líquido no `R_10` M1 que justifique o custo de reescrever adaptadores para um framework focado em livro de ofertas contínuo.
- Contratos binários Rise/Fall de 60s com empate perdendo nos dois lados e payout líquido por cotação não são modelados nativamente pelo NautilusTrader.

## Condições Objetivas para Reabertura

A avaliação de spike real no NautilusTrader só deve ser reaberta quando **ao menos uma** das condições abaixo for satisfeita:

1. Conclusão da **Fase 9** (28 dias de calibração + 28 dias de confirmação prospectiva) com edge positivo estatisticamente significativo (limite inferior do bootstrap em blocos pareados > 0 contra abstenção e contra o baseline sem Laya) e aprovação manual explícita; ou
2. Expansão formal do escopo operacional para múltiplos ativos ou mercados de livro contínuo/CFDs onde o modelo de posição do NautilusTrader traga vantagem direta.
