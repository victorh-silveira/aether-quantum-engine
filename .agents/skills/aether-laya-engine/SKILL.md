---
name: aether-laya-engine
description: "Execucao, diagnostico e manutencao do motor continuo Laya System 1 no R_10 M5."
---

# Skill: Aether Laya Engine (`R_10` M5 Continuo)

## Fluxo Operacional
O menu `make help` e compacto: App, CI/CD e Docker, somente comandos essenciais e descricoes objetivas em uma frase. Nao incluir metadados ou tutoriais no menu. No ambiente instalado, a rotina diaria usa `docker-up` e `app-run` com o modelo base `convaiinnovations/laya`.

1. Subir infraestrutura Docker: `make docker-up` (Redis, TimescaleDB, MinIO, Prometheus, Grafana, Tempo).
2. Executar motor continuo: `make app-run` (Conda `deriv-api`, Python 3.13, `laya==0.5.5`).
3. Verificar logs em `logs/engine.log` contendo `INDICATORS | R_10 M5 ...` e `LAYA_DECISION | R_10 M5 dir=CALL|PUT ...`.

## Manutencao
- Indicadores: `src/domain/indicators/technical_indicators.py`
- Modelo de decisao: `src/domain/models/laya_decision.py`
- Kelly Seletivo e Slippage: `src/domain/risk/kelly_recovery.py` (`kelly_selective`, `floor_enabled: false`, `max_base_pct: 0.0125`, teto `5%`) + `SPOT_SLIP_VETO` (`0.18 ATR`), com saldo e payout revalidados na proposta final.
- Adapter Laya: `src/infrastructure/inference/laya_decision_adapter.py`
- Contexto completo: `src/infrastructure/inference/laya_context.py`; conferir `sig`, `rubric` e `dropped=0` no evento `LAYA_CONTEXT`. O teste com o tokenizer do checkpoint verifica os IDs integrais da instrução e dos dois critérios em ambas as ordens.
- Exibicao: indicadores, probabilidades, confianca, latencia e dinheiro com duas casas decimais; nao arredondar dados internos ou metricas Prometheus.
- Dados: `StreamHandler.get_closed_candles(symbol, 300)` exige M5 fechado, sem fallback diario; warmup minimo de 51 barras.
- Validacao offline: `python -m tools.laya_inference_probe` com pesos locais e sem executor de ordens. Nao exigir variacao artificial de probabilidades ou prometer rentabilidade.
- Orquestrador continuo: `src/application/services/orchestrator/trading_cycle_entry.py`

- Validação prospectiva: `python -m tools.laya_shadow` consulta propostas demo e registra resultados hipotéticos por ticks. O relatório de `tools.laya_shadow_report` inclui os sinais vetados e o primeiro contraimpulso.

- Replay direcional: usar `tools.laya_direction_replay` para comparar as duas rubricas nas mesmas velas M5. O relatório mede CALL, PUT, acertos que mudaram e Brier sem seleção por score.

- Use `tools.laya_shadow --keltner` para medir apenas a contribuição do veto de Keltner, com a rubrica operacional e a mesma cotação em ambos os cenários.
