---
name: aether-surface-sync
description: "Protocolo obrigatorio de sincronizacao de todos os .md e .mdc, higienizacao de codigo e fechamento operacional apos qualquer alteracao."
---

# Skill: Surface Sync (.md e .mdc)

Procedimento operacional padrao para sincronizacao de documentacao, governanca do harness de agentes, higienizacao de codigo morto e fechamento de entrega do **Aether Quantum Engine** em ambiente **WSL Linux (Bash)**. Deve ser executado obrigatoriamente apos qualquer alteracao em qualquer arquivo do repositorio (`src/`, `config/`, `tests/`, `scripts/`, `tools/`, `infra/`, `Makefile`, `.github/` ou `.agents/`).

---

## 1. Contexto e Pre-requisitos

Antes de iniciar o ciclo de sincronizacao e fechamento, consultar obrigatoriamente:

- **Regra Soberana:** `.agents/rules/aether-surface-sync.mdc`
- **Regras Complementares:** `.agents/rules/aether-testing-git.mdc` e `.agents/rules/aether-architecture-senior.mdc`
- **Documentacao de Governanca:** `docs/engineering-surface-sync.md` e `docs/agent-coverage.md`

---

## 2. Mapa de Impacto Obrigatorio

Identifique a origem das alteracoes realizadas no diff e revise/atualize todos os artefatos correspondentes:

| Origem da Alteracao | Artefatos de Atualizacao Obrigatoria |
| :--- | :--- |
| **`config/settings.json` ou knobs** | `AGENTS.md`, `README.md`, `docs/engineering-settings-ssot.md`, `docs/strategy-laya.md`, `docs/binary-senior-playbook.md`, `.agents/rules/aether-settings-ssot.mdc`, `.agents/agents/arquiteto-de-software-senior.md` |
| **`src/domain/indicators/` ou `src/infrastructure/inference/`** | `AGENTS.md`, `README.md`, `docs/strategy-laya.md`, `docs/engineering-settings-ssot.md`, `.agents/rules/aether-laya-decision.mdc`, `.agents/skills/aether-laya-engine/SKILL.md`, `.agents/agents/arquiteto-de-software-senior.md` |
| **`src/domain/risk/` ou `skip_policy`** | `AGENTS.md`, `README.md`, `docs/strategy-laya.md`, `docs/binary-senior-playbook.md`, `.agents/rules/aether-risk-sizing.mdc`, `.agents/agents/arquiteto-de-software-senior.md` |
| **`src/application/services/orchestrator/`, Deriv WS ou settlement** | `docs/engineering-orchestrator.md`, `docs/engineering-settlement.md`, `docs/deriv-api-aether.md`, `.agents/rules/aether-orchestrator-infra.mdc`, `.agents/skills/aether-orchestrator-ops/SKILL.md` |
| **`infra/`, `Makefile`, dependencias ou CI/CD** | `README.md`, `docs/infra-docker.md`, `docs/engineering-devops-cloudops-senior.md`, `docs/structure.md`, `docs/engineering-python-deps.md`, `.agents/rules/aether-architecture-senior.mdc`, `.agents/rules/aether-devops-cloudops.mdc`, `.agents/skills/aether-devops-cloudops/SKILL.md`, `.agents/agents/arquiteto-de-software-senior.md`, `.agents/agents/devops-senior.md` |
| **Telemetria, Prometheus, Grafana, Tempo ou logs** | `docs/engineering-observability.md`, `docs/engineering-logging-inventory.md`, `.agents/rules/aether-observability-telemetry.mdc`, `.agents/skills/aether-observability-telemetry/SKILL.md`, `.agents/agents/observabilidade-senior.md` |
| **`.agents/` (rules, skills, agents)** | `docs/agent-coverage.md`, `docs/engineering-surface-sync.md`, `AGENTS.md` |

---

## 3. Procedimento Operacional Passo a Passo

### Etapa 1 — Atualizacao de Superficie (`.md` e `.mdc`)
1. Revisar e atualizar todos os documentos (`AGENTS.md`, `README.md`, `docs/*.md`) e artefatos do harness (`.agents/rules/*.mdc`, `.agents/skills/*/SKILL.md`, `.agents/agents/*.md`) mapeados na Secao 2.
2. Garantir que todas as descricoes estejam em **PT-BR** e com **zero emojis**.

### Etapa 2 — Higienizacao de Codigo e Logica Morta
1. Inspecionar o `git diff` completo para eliminar funcoes, classes, imports, variaveis, flags, configuracoes ou ramos inalcancaveis/obsoletos.
2. Confirmar conformidade estatica via `vulture` e `ruff`, alem do limite estrutural de **300 linhas** por arquivo em `src/**/*.py` e **100%** de docstrings (Interrogate).

### Etapa 3 — Auditoria de Valores Residuais (`grep`)
1. Executar busca textual em todos os `.md` e `.mdc` por parametros antigos, caminhos renomeados, periodos de indicadores alterados ou comandos Make obsoletos, eliminando qualquer divergencia entre codigo, `config/settings.json` e documentacao.

### Etapa 4 — Validacao Automatizada e Cobertura (`100%`)
1. Validar a integridade cruzada do harness de agentes (`test_agent_coverage_matrix.py`).
2. Executar a suite de lint e testes unitarios exigindo **100.00% de cobertura** em `src/` e suite nativa Rust verde.

### Etapa 5 — Commit, Rebase e Runtime
1. Commitar as alteracoes com hooks `pre-commit` ativos utilizando Conventional Commits em PT-BR (`commitlint`).
2. Sincronizar o historico remoto com `git pull --rebase`.
3. Subir ou validar o runtime operacional (`make app-run`) quando aplicavel ou solicitado.

---

## 4. Comandos de Verificacao e Fechamento (WSL Bash)

| Etapa | Comando | Objetivo |
| :--- | :--- | :--- |
| **Busca Residual** | `grep -rn "<termo_antigo>" AGENTS.md README.md docs/ .agents/` | Detecta parametros, caminhos ou comandos obsoletos na documentacao e regras. |
| **Matriz de Agentes** | `pytest tests/unit/repo/test_agent_coverage_matrix.py -v` | Valida cobertura e sincronizacao entre regras `.mdc`, skills, agentes e `docs/`. |
| **Lint e Cobertura** | `make app-lint && make app-test` | Valida Ruff, Interrogate (`100%`), Vulture, `<= 300` linhas, Rust e **100%** de cobertura. |
| **Commit Governado** | `scripts/wsl/commit.sh` (ou `make app-commit`) | Executa `pre-commit` e registra Conventional Commit em PT-BR (`commitlint`). |
| **Sincronia Git** | `git pull --rebase` | Atualiza a branch local mantendo historico linear. |
| **Execucao Runtime** | `make app-run` | Inicia e valida o motor continuo `R_10` M5 (quando aplicavel). |

---

## 5. Criterios de Aceite (Definition of Done)

Nenhuma alteracao no repositorio pode ser encerrada ou commitada sem cumprir integralmente:

1. **Zero Divergencia:** Nenhum `.md` ou `.mdc` desatualizado ou contendo valores/caminhos antigos frente ao codigo-fonte e a `config/settings.json`.
2. **Codigo Limpo:** Zero codigo morto (`vulture`), zero imports/variaveis nao utilizadas (`ruff`) e zero emojis nos artefatos alterados.
3. **Suite 100% Verde:** `test_agent_coverage_matrix.py`, `make app-lint` e `make app-test` aprovados com **100.00% de cobertura** em `src/`.
4. **Fechamento Git:** Commit realizado via `scripts/wsl/commit.sh` (ou `make app-commit`) seguido de `git pull --rebase`.