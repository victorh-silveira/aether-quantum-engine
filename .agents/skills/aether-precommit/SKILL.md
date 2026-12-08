---
name: aether-precommit
description: "Execucao e correcao de falhas de pre-commit, Ruff, Interrogate, Vulture e cobertura 100%."
---

# Skill: Execucao e Validacao de Pre-commit

Procedimento operacional padrao para execucao dos gates de qualidade estatica, cobertura de testes unitarios, auditoria de seguranca e governanca de commits do **Aether Quantum Engine** em ambiente **WSL Linux (Bash)**.

---

## 1. Contexto e Pre-requisitos

Antes de iniciar qualquer correcao ou validacao de pre-commit, consultar obrigatoriamente:

- **Padroes de Engenharia:** `docs/engineering-standards.md`
- **Regras Vinculadas:** `.agents/rules/aether-testing-git.mdc`, `.agents/rules/aether-architecture-senior.mdc` e `.agents/rules/aether-surface-sync.mdc`

---

## 2. Pipeline Unificado de Verificacao

Executar os comandos abaixo na raiz do repositorio (WSL Bash) antes de qualquer commit ou encerramento de tarefa:

| Etapa | Comando | Escopo Validado |
| :--- | :--- | :--- |
| **1. Qualidade Estatica** | `make app-lint` | Ruff (`check` e `format`), Interrogate (`100%`), Vulture, limite estrutural (`<= 300` linhas), JSON/YAML, Shell (`bash -n`), Rust (`clippy -D warnings`). Bandit e Gitleaks rodam no estagio de seguranca do pre-commit. |
| **2. Cobertura e Testes** | `make app-test` | Suite unitaria e de integracao (`pytest`) exigindo **100.00% de cobertura** em `src/` e `cargo test` verde. |
| **3. Matriz de Agentes** | `pytest tests/unit/repo/test_agent_coverage_matrix.py -v` | Integridade e cobertura cruzada entre codigo, regras `.mdc`, skills, subagentes e documentacao `.md`. |

---

## 3. Matriz de Diagnostico e Remediacao

Ao identificar falhas no pipeline, aplicar a correcao correspondente conforme a tabela abaixo:

| Gate / Ferramenta | Causa da Falha | Acao Corretiva Obrigatoria |
| :--- | :--- | :--- |
| **Ruff (`check` / `format`)** | Violacoes de estilo, ordenacao de imports ou formatacao. | Executar `/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe -m ruff check --fix src` e formatar o codigo afetado. |
| **Interrogate (`< 100%`)** | Modulos, classes, funcoes ou metodos sem docstring. | Adicionar docstrings descritivas em **PT-BR** (sem emojis) cobrindo 100% dos simbolos publicos e internos. |
| **Vulture** | Codigo morto, imports nao utilizados, variaveis ou ramos inalcancaveis. | Remover integralmente qualquer codigo ou configuracao nao referenciada. |
| **Limite Estrutural (`> 300` linhas)** | Arquivo em `src/**/*.py` excedendo o teto de 300 linhas. | Decompor o arquivo em submodulos coesos respeitando as fronteiras DDD/Hexagonal. |
| **Cobertura (`< 100.00%`)** | Linhas ou branches em `src/` sem exercicio nos testes. | Criar testes unitarios deterministicos em `tests/` cobrindo todos os fluxos e casos de borda. |
| **Core Nativo (Rust)** | Warnings no `clippy` ou falha em `cargo test`. | Corrigir alertas estaticos e validar `native/aether_core/` com `cargo test` e `clippy -D warnings`. |
| **Seguranca (Bandit / Gitleaks)** | Padrao inseguro ou possivel segredo exposto no diff. | Eliminar vulnerabilidades estaticas e mover qualquer credencial para variaveis de ambiente. |

---

## 4. Governanca de Commit (`commitlint`)

Apos todas as verificacoes passarem sem erros:

1. **Sincronizacao de Superficie:** Confirmar que todos os arquivos `.md` e `.mdc` afetados pela mudanca foram atualizados (`aether-surface-sync`).
2. **Execucao do Commit:** Utilizar exclusivamente `scripts/wsl/commit.sh` ou `make app-commit` (mantendo os hooks `pre-commit` ativos).
3. **Padrao da Mensagem:** Redigir em **Conventional Commits (PT-BR)** validado pelo `commitlint`, com **corpo nao vazio**, linhas de no maximo **100 caracteres** e **zero emojis**.

---

## 5. Criterios de Aceite (Definition of Done)

Nenhuma entrega pode ser considerada concluida sem cumprir integralmente:

1. `make app-lint` executado com **zero erros ou warnings** (Ruff, Interrogate `100%`, Vulture, `<= 300` linhas, Rust, Infra e Seguranca).
2. `make app-test` executado com **100.00% de cobertura** em `src/` e suite Rust verde.
3. `tests/unit/repo/test_agent_coverage_matrix.py` aprovado e superficie `.md`/`.mdc` sincronizada.
4. Commit realizado via `make app-commit` ou `scripts/wsl/commit.sh` conforme as regras do `commitlint`.