---
name: aether-surface-sync
description: "Protocolo obrigatorio de sincronizacao de todos os .md e .mdc apos qualquer alteracao."
---

# Skill: Surface Sync (.md e .mdc)

Sempre que qualquer linha de codigo ou arquivo do repositorio for alterado, executar o ciclo completo seguindo `.agents/rules/aether-surface-sync.mdc`:

1. Mapear e atualizar todos os `.md` e `.mdc` afetados (`AGENTS.md`, `README.md`, `docs/*.md`, `.agents/rules/*.mdc`, `.agents/skills/*/SKILL.md`, `.agents/agents/*.md`, `docs/agent-coverage.md`).
2. Validar higienizacao: verificar codigo morto (`vulture`), imports/variaveis nao usadas (`ruff`) e logica morta ou obsoleta.
3. Rodar busca (`grep`) por valores antigos (parametros, caminhos, periodos, comandos Make) em todos os `.md` e `.mdc`.
4. Validar com `pytest tests/unit/repo/test_agent_coverage_matrix.py -v` e `make app-lint && make app-test` (`100%` cobertura).
5. Prosseguir com commit (`scripts/wsl/commit.sh` com `pre-commit`), `git pull --rebase` e `make app-run` quando aplicavel.
