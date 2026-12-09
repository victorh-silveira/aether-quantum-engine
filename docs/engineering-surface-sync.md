# Surface sync (fechamento obrigatorio de mudanca)

Toda alteracao em qualquer arquivo do repositorio (`src/`, `config/`, `tests/`, `scripts/`, `tools/`, `infra/`, `Makefile`, `.github/`, `.agents/`) exige revisar e atualizar todos os arquivos `.md` e `.mdc` relacionados antes do encerramento ou commit.

Rule soberana: `aether-surface-sync.mdc`. Skill: `aether-surface-sync`.

## O que sincronizar

| Mudanca | Arquivos `.md` e `.mdc` afetados |
|---------|----------------------------------|
| `config/settings.json` ou knobs | `AGENTS.md`, `README.md`, `docs/engineering-settings-ssot.md`, `docs/strategy-laya.md`, `docs/binary-senior-playbook.md`, `aether-settings-ssot.mdc`, `arquiteto-de-software-senior.md` |
| Assinaturas do estado e da rubrica no log de inferência | `engineering-logging-inventory.md`, `engineering-observability.md` e [protocolo de comparação](validacao-rubrica-laya.md) |
| Indicadores M5 ou inferencia Laya | `AGENTS.md`, `README.md`, `docs/strategy-laya.md`, `docs/engineering-settings-ssot.md`, `aether-laya-decision.mdc`, `aether-laya-engine/SKILL.md`, `arquiteto-de-software-senior.md` |
| Risco Kelly, slippage ou `skip_policy` | `AGENTS.md`, `README.md`, `docs/strategy-laya.md`, `docs/binary-senior-playbook.md`, `aether-risk-sizing.mdc`, `arquiteto-de-software-senior.md` |
| Orquestrador M5, Deriv WS ou settlement | `docs/engineering-orchestrator.md`, `docs/engineering-settlement.md`, `docs/deriv-api-aether.md`, `aether-orchestrator-infra.mdc`, `aether-orchestrator-ops/SKILL.md` |
| Infra Docker, DevOps, CloudOps ou CI/CD | `README.md`, `docs/infra-docker.md`, `docs/engineering-devops-cloudops-senior.md`, `docs/structure.md`, `docs/engineering-python-deps.md`, `aether-architecture-senior.mdc`, `aether-devops-cloudops.mdc`, `aether-devops-cloudops/SKILL.md`, `arquiteto-de-software-senior.md`, `devops-senior.md` |
| Telemetria, Prometheus, Grafana, Tempo ou logs | `docs/engineering-observability.md`, `docs/engineering-logging-inventory.md`, `aether-observability-telemetry.mdc`, `aether-observability-telemetry/SKILL.md`, `observabilidade-senior.md` |
| Harness `.agents/` (rules, skills, agents) | `docs/agent-coverage.md`, `docs/engineering-surface-sync.md`, `AGENTS.md` |

A coleta em sombra e os recortes diagnósticos acompanham o protocolo em [validacao-rubrica-laya.md](validacao-rubrica-laya.md).

## Ordem de fechamento

1. Codigo + testes da mudanca (`100%` cobertura).
2. Revisao e atualizacao de todos os `.md` e `.mdc` (documentacao e harness de agentes) relacionados.
3. Higienizacao: validar ausencia de codigo morto (`vulture`), imports/variaveis obsoletas (`ruff`) e logica morta.
4. `pytest tests/unit/repo/test_agent_coverage_matrix.py -v` e `make app-lint && make app-test`.
5. Commit em PT-BR via `scripts/wsl/commit.sh` (com `pre-commit`), `git pull --rebase` e `make app-run` (quando aplicavel).

Mudanças na pergunta direcional do Laya atualizam o protocolo de [validação por fechamento](validacao-rubrica-laya.md#comparação-direcional).

Mudanças nas comparações de políticas em sombra atualizam o [protocolo de validação](validacao-rubrica-laya.md#keltner-isolado-em-sombra).

Mudanças na stake inicial do Kelly atualizam a documentação de risco, o SSOT, o fluxo de proposta e a referência de logging.

Para mudancas de configuracao, rodar `pytest -o addopts= tests/unit/application/test_doctrine_settings_ssot.py -v` para diagnostico focado e `make app-test` para cobertura integral.
