# Registro de Experimentos (Fase 0)

Controle formal de multiplas comparacoes para o motor **Aether Quantum Engine** (`R_10`, M1, Rise/Fall 60s).

## Regras de Governanca

1. Toda hipotese deve ser registrada **antes** da execucao na janela de confirmacao.
2. Janelas utilizadas para ajuste de hiperparametros, limiares ou rubricas **nao podem** ser reutilizadas como prova final.
3. Resultados negativos devem ser preservados integralmente.
4. Nenhuma promocao ocorre automaticamente (`sombra -> demo stake minima fixa -> demo controlada -> revisao`).

## Experimentos Registrados

| ID | Data | Hipotese | Janela Dev | Janela Confirmacao | Metrica Primaria | Resultado | Decisao |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `EXP-000` | 2026-12-21 | Baseline M5 legado (`docs/validacao-rubrica-laya.md`) | Historica M5 | Confirmacao M5 | Retorno/stake (payout 78%) | -10,72% a -14,26% (WR ~50,46%-50,84%) | Descartado como evidencia de edge |
| `EXP-001` | 2026-12-26 | Fundacoes quantitativas M1 (`b057179c`, PR #10) | N/A (infra) | N/A | Cobertura 100% linha/branch + contratos | 24/24 testes, 100% linha/branch, `mypy --strict` OK | Aprovado como base |
| `EXP-002` | Pendente | Baseline tabular sem Laya vs abstenção (`R_10` M1) | 28d UTC | 28d UTC (purga >= 1d) | Retorno/ciclo (IC95% bootstrap blocos) | Aguardando coleta Parquet | Planejado |
| `EXP-003` | Pendente | Logistica multinomial com features + scores Laya (`contract-m1-v1`) | 28d UTC | 28d UTC (purga >= 1d) | Retorno/ciclo vs abstenção e vs `EXP-002` | Aguardando coleta Parquet | Planejado |
| `EXP-004` | Pendente | Comparacao de gates virtuais (`0/1/2/3` perdas) e EV conservador | 28d UTC | 28d UTC (purga >= 1d) | Retorno/ciclo e drawdown maximo | Aguardando `EXP-002`/`EXP-003` | Planejado |
