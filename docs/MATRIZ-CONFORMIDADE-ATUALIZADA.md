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
| PR #20 (Fase 10) | Portão fail-closed de pré-voo, plano de interrupção e matriz atualizada | PR atual | Pré-voo/plano prontos; execução `BLOQUEADA_ATE_APROVACAO_FASE_9` | Requer aprovação manual da Fase 9 antes de operar |

## Pendências Temporais e Operacionais (Não Automatizáveis)

1. Coleta em TimescaleDB em conta demo/sombra, exportação de snapshot real, treino offline e congelamento dos artefatos reais (`artifact_baseline`, `artifact_with_laya`), com registro do `artifact_hash` em `config/protocols/fase9_preregistration.json` e dos diretórios em `config/settings.json`.
2. Execução contínua de 28 dias corridos da confirmação prospectiva da Fase 9 sem tuning.
3. Aprovação manual explícita após a avaliação da Fase 9 para liberar a execução controlada da Fase 10.
