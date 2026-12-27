# Matriz Completa de Conformidade Atualizada (`R_10` M1)

Data de atualização: 26/12/2026

| Etapa / PR | Escopo | Branch | Status de Implementação e CI | Observação |
| --- | --- | --- | --- | --- |
| PR #11 (PR 1) | Freios reais de risco, kill-switch Redis fail-closed, `fixed_min`, correções 2.1–2.10 | `fix/risk-brakes-real-state` | Implementado; CI verde | Aguardando merge na `main` |
| PR #12 (PR 2) | `FeatureVector` e rubrica versionada no caminho real | `feat/feature-vector-rubric-runtime` | Implementado; CI verde | Aguardando merge na `main` |
| PR #13 (PR 3) | Dataset contratual completo em 5 tabelas, qualidade e retenção | `feat/contractual-dataset-complete` | Implementado; CI verde | Aguardando merge na `main` |
| PR #14 (PR 4) | Pipeline offline, split purgado, calibração 3 classes, ablação e artefato | `feat/offline-training-calibration-artifact` | Implementado; CI verde | Aguardando merge na `main` |
| PR #15 (PR 5) | Sombra unificada integrada no `Observer`, EV conservador (`0.02`), relatório e ADR-005 | `feat/unified-shadow-ev-policy` | Implementado; CI verde | Aguardando merge na `main` |
| PR #16 (PR 6) | MinIO/Tempo opcionais, settings tipados estritos, remoção de senha DSN, portas e teto de acoplamento | `feat/optional-infra-typed-settings-ports` | Implementado; CI verde | Aguardando merge na `main` |
| PR #17 (PR 7) | Benchmark real do checkpoint Laya (CPU vs RTX 4060 CUDA), fallback e decisão CPU/GPU/Rust | `feat/real-laya-benchmark-hw-decision` | Implementado; CI verde | `cuda/bf16` p99 = `95.85 ms`; CPU p99 = `5388.92 ms` |
| PR #18 (PR 8) | Formalização do adiamento do NautilusTrader (`ADR-006`) e parecer honesto | `docs/defer-nautilus-trader-decision` | `ADIADO POR DECISAO`; CI verde | Reabertura condicionada à Fase 9 ou escopo multiativo |
| PR #19 (Fase 9) | Pré-registro formal e avaliador determinístico dos 9 critérios da Fase 9 | `feat/prospective-confirmation-protocol` | Protocolo/código pronto; coleta `PENDENTE_TEMPORAL` | Requer 28 dias corridos reais sem tuning |
| PR #20 (Fase 10) | Portão fail-closed de pré-voo, plano de interrupção e matriz atualizada | `feat/controlled-demo-preflight-and-matrix` | Pré-voo/plano pronto; execução `BLOQUEADA_ATE_APROVACAO_FASE_9` | Requer aprovação manual da Fase 9 antes de operar |
