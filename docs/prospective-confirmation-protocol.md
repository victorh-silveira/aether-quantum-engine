# Protocolo de Confirmacao Prospectiva e Demo Controlada (Fases 9 e 10)

Data: 26/12/2026
Escopo: `R_10`, velas M1 (60s), contrato Rise/Fall 60s, empate perde nos dois lados.

## Pre-registro (Fase 9)

Antes de iniciar a coleta da janela de confirmacao, congelar no manifesto do experimento:

- `code_commit`, `config_hash`, `feature_version` (`fv-m1-v1`), `rubric_version` (`contract-m1-v1`);
- `laya_revision` e artefato do modelo calibrado (imutavel durante toda a janela);
- Janela de treino: `28 dias UTC`; purga minima: `1 dia UTC`; janela de confirmacao: `28 dias UTC`;
- Metrica primaria: **retorno por ciclo contra abstencao** (incluindo vetos e lacunas explicitas).

### Criterios de Aceitacao para Promocao Manual

1. Cobertura de fronteiras >= `90%`.
2. Limite inferior do IC95% (bootstrap pareado por dias UTC) de retorno por ciclo **> 0**.
3. Brier score e log-loss melhores que o baseline sem Laya (caso o Laya seja mantido).
4. Drawdown maximo dentro do teto aprovado (`risk_management.brakes.max_drawdown_pct`).
5. Zero lacunas criticas sem registro explicito.
6. Latencia p99 dentro da janela de entrada de `15s`.
7. Reconciliacao integral das compras demo.

> [!IMPORTANT]
> Se o resultado for negativo ou inconclusivo, **nao promover** e registrar o resultado integralmente em `docs/experiment-registry.md`.

## Demo Controlada (Fase 10)

Pre-condicoes obrigatorias:

- Confirmacao prospectiva (Fase 9) aprovada manualmente;
- Freios `risk_management.brakes` ativos (`stop_loss_pct`, `max_drawdown_pct`, `max_trades_per_session`, `max_consecutive_losses`, `cooldown_seconds`);
- Stake fixa minima durante toda a validacao operacional;
- Nenhuma compra duplicada ou `UNKNOWN` nao reconciliada;
- Comparacao continua entre resultado proxy (ticks) e liquidacao oficial Deriv.
