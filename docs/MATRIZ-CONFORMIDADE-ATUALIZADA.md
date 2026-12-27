# Matriz Completa de Conformidade Atualizada (`R_10` M1)

Data de atualização: 27/12/2026

| Etapa / PR | Escopo | Commit na `main` | Status de Implementação e CI | Observação |
| --- | --- | --- | --- | --- |
| PR #11 (PR 1) | Freios reais de risco, kill-switch Redis fail-closed, `fixed_min`, correções 2.1–2.10 | `aa5cd6f4` | Mergeado na `main`; CI verde | Freios, kill-switch e `fixed_min` integrados |
| PR #12 (PR 2) | `FeatureVector` estrito e rubrica versionada no caminho real | `5460f8b0` | Mergeado na `main`; CI verde | `FeatureVector` propagado ponta a ponta |
| PR #13 (PR 3) | Dataset contratual completo em 5 tabelas, qualidade e retenção | `f6ba5c5d` | Mergeado na `main`; CI verde | Features canônicas, nulos explícitos e bloqueio de duplicidade |
| PR #14 (PR 4) | Pipeline offline, split purgado, calibração 3 classes, ablação e artefatos | `dd4f5f7b` | Mergeado na `main`; CI verde | Payout PUT real, ECE, ablação completa e artefatos separados |
| PR #15 (PR 5) | Sombra unificada integrada no `Observer`, EV conservador (`0.02`), relatório e ADR-005 | `4698a384` | Mergeado na `main`; CI verde | `schema_version` unificado (`dataset-m1-v2`) e lacunas persistidas |
| PR #16 (PR 6) | MinIO/Tempo opcionais, settings tipados estritos, remoção de senha DSN, portas e teto de acoplamento | `c7da81fa` | Mergeado na `main`; CI verde | `RuntimeComposition` injetado no `Orchestrator` |
| PR #17 (PR 7) | Benchmark real do checkpoint Laya (CPU vs RTX 4060 CUDA), fallback e decisão CPU/GPU/Rust | `7bf04f72` | Mergeado na `main`; CI verde | `cuda/fp16` p99 = `106.70 ms`; `cuda/bf16` p99 = `109.46 ms`; `cpu/fp32` p99 = `6160.84 ms`; RSS `1688–3161 MB` |
| PR #18 (PR 8) | Formalização do adiamento do NautilusTrader (`ADR-006`) e parecer honesto | `4e36cbb6` | Mergeado na `main` (`ADIADO POR DECISAO`); CI verde | Reabertura condicionada à Fase 9 ou escopo multiativo |
| PR #19 (Fase 9) | Pré-registro formal e avaliador determinístico dos 9 critérios da Fase 9 | `dea9f51e` | Mergeado na `main`; coleta `PENDENTE_TEMPORAL` | Requer 28 dias corridos reais sem tuning |
| PR #20 (Fase 10) | Portão fail-closed de pré-voo, plano de interrupção e matriz atualizada | `540720ba` | Pré-voo/plano prontos; execução `BLOQUEADA_ATE_APROVACAO_FASE_9` | Requer aprovação manual da Fase 9 antes de operar |
| Snapshot Real & Congelamento | Exportação TimescaleDB (`R10-M1-REAL-20261227`), treino offline, artefatos congelados, `rubric_hash` real e `decide_demo_ev` ligado | Branch atual | Artefatos congelados; `negative_result: true` | 207 fronteiras observadas, 206 elegíveis (`109 CALL`, `97 PUT`); `enforce_artifact_for_demo: false` até Fase 9 |

## Artefatos Congelados (`R10-M1-REAL-20261227`)

- **Snapshot:** `docs/research/R10-M1-REAL-20261227/R10-M1-REAL-20261227.json` (manifesto `76cc63720924eb0f5cded4ea5675c9d2881562505aaba6f7c55e1333da2bb5b5`, 207 observadas, 206 elegíveis, 1 inelegível por `missing_label`).
- **Artefato com Laya (`logistic_with_laya`):** `config/models/r10_m1_v1/artifact_with_laya` (digest `c119d6592e257feeedf8273e1317813aac0b2e7a21b7ce47bbd99b465201255f`, `brier_after=0.5068`, `ece=0.1276`, `negative_result=true`).
- **Artefato baseline (`logistic` sem Laya):** `config/models/r10_m1_v1/artifact_baseline` (digest `95ad6cf80b80d5a7cd8d65ac71cc0e119db5cec9518aee96f48465ba046409e6`, `brier_after=0.5186`, `ece=0.1347`).
- **SSOT & Pré-registro:** registrados em `config/settings.json` (`laya.unified_shadow`) e `config/protocols/fase9_preregistration.json` (`status: ARTEFATO_CONGELADO_AGUARDANDO_28D`).

## Pendências Temporais e Operacionais (Não Automatizáveis)

1. Execução contínua de 28 dias corridos da confirmação prospectiva da Fase 9 a partir dos artefatos congelados em `config/models/r10_m1_v1/`, sem tuning.
2. Aprovação manual explícita após a avaliação da Fase 9 para ativar `enforce_artifact_for_demo=true` e liberar a execução controlada da Fase 10.
