# Matriz de Cobertura de Agentes (100%)

Cada superficie tecnica do Aether Quantum Engine possui cobertura enxuta e estrita formada por **documentacao tecnica + regra (.mdc) + habilidade (skill)**. O ponto de entrada soberano e o [`AGENTS.md`](../AGENTS.md).

O harness de agentes reside na pasta [`.agents/`](../.agents/) (9 rules `alwaysApply: true`, 8 skills essenciais e 5 agentes senior cobrindo Arquitetura, Engenharia de Sistemas, DevOps, CloudOps, Trader Quant, QA, Tester, Observabilidade e Telemetria).

A sincronizacao e testada automaticamente em `tests/unit/repo/test_agent_coverage_matrix.py`.

## Matriz

| Superficie | Doc | Rule (`.agents/rules/`) | Skill (`.agents/skills/`) |
|------------|-----|-------------------------|---------------------------|
| Arquitetura senior, DDD puro, CPython 3.13, Polars e Rust | [engineering-architecture-senior.md](engineering-architecture-senior.md) + [arquitetura.md](arquitetura.md) | `aether-architecture-senior.mdc` | `aether-orchestrator-ops` |
| Motor continuo Laya System 1 (`R_10` M5, GPU CUDA) | [strategy-laya.md](strategy-laya.md) + [arquitetura.md](arquitetura.md) | `aether-laya-decision.mdc` | `aether-laya-engine` |
| Indicadores multiescala M5 (`laya.indicators`) | [strategy-laya.md](strategy-laya.md) | `aether-laya-decision.mdc` + `aether-architecture-senior.mdc` | `aether-laya-engine` |
| Gestao de risco (`kelly_selective`), `skip_policy` e slippage | [strategy-laya.md](strategy-laya.md) + [binary-senior-playbook.md](binary-senior-playbook.md) | `aether-risk-sizing.mdc` | `aether-session-review` |
| Orquestrador M5 e Deriv WSS / reconciliacao | [engineering-orchestrator.md](engineering-orchestrator.md) + [deriv-api-aether.md](deriv-api-aether.md) | `aether-orchestrator-infra.mdc` | `aether-orchestrator-ops` |
| Settlement Redis ZSET e TimescaleDB | [engineering-settlement.md](engineering-settlement.md) | `aether-orchestrator-infra.mdc` | `aether-orchestrator-ops` |
| Observabilidade e Telemetria (Prometheus, Tempo, Grafana, Logs) | [engineering-observability.md](engineering-observability.md) + [engineering-logging-inventory.md](engineering-logging-inventory.md) | `aether-observability-telemetry.mdc` | `aether-observability-telemetry` |
| DevOps, CloudOps e Infra Docker (6 containers, SQL, CI/CD) | [infra-docker.md](infra-docker.md) + [engineering-devops-cloudops-senior.md](engineering-devops-cloudops-senior.md) | `aether-devops-cloudops.mdc` | `aether-devops-cloudops` |
| Settings SSOT (`config/settings.json`) | [engineering-settings-ssot.md](engineering-settings-ssot.md) | `aether-settings-ssot.mdc` | `aether-settings-change` |
| QA Senior, Tester Senior (100% cov), lint e commits PT-BR | [engineering-standards.md](engineering-standards.md) + [WORKFLOWS.md](../.github/workflows/WORKFLOWS.md) | `aether-testing-git.mdc` | `aether-precommit` |
| Validação pareada das rubricas do Laya | [Protocolo, reprodução e coleta em sombra](validacao-rubrica-laya.md) | `aether-laya-decision.mdc` | `aether-session-review` |
| Revisao de sessao e auditoria estatistica | [llm-trading-doctrine.md](llm-trading-doctrine.md) + [sample-size-lln.md](sample-size-lln.md) | `aether-risk-sizing.mdc` | `aether-session-review` |
| Sincronizacao obrigatoria de `.md` e `.mdc` | [engineering-surface-sync.md](engineering-surface-sync.md) | `aether-surface-sync.mdc` | `aether-surface-sync` |

## Rules alwaysApply

Todas as 9 rules em `.agents/rules/*.mdc` estao com `alwaysApply: true`.

A revisão de frequência usa o [replay pareado de política](validacao-rubrica-laya.md) e os motivos econômicos no log do orquestrador.

A comparação direcional entre fechamentos está documentada no [protocolo de validação](validacao-rubrica-laya.md#comparação-direcional).

A recotação conservadora do Kelly tem regressões no módulo `test_laya_final_quote.py` e o contrato está descrito no [guia do orquestrador](engineering-orchestrator.md).

A validação de filtros inclui o [Keltner isolado em sombra](validacao-rubrica-laya.md#keltner-isolado-em-sombra), com cobertura no módulo `test_laya_shadow.py`.

A regra de stake inicial e sua revalidação estão cobertas nos testes de Kelly e de proposta final.

A suite `tests/unit/application/test_doctrine_settings_ssot.py` valida diretamente ativo, horizonte M5 e invariantes de risco do JSON versionado.
