---
name: aether-devops-cloudops
description: "Operacao Docker Compose (6 containers), hardening, SQL TimescaleDB, Makefile e workflows CI/CD."
---

# Skill: DevOps & CloudOps Senior

Procedimento operacional padrao para provisionamento, hardening, manutencao de persistencia e automacao CI/CD da infraestrutura do **Aether Quantum Engine** em ambiente **WSL Linux (Bash)**.

---

## 1. Runbook de Operacao Docker (`core,telemetry`)

A stack oficial e composta exclusivamente pelos **6 containers** ativos (`redis`, `timescaledb`, `minio`, `prometheus`, `tempo`, `grafana`) definidos em `infra/docker/docker-compose.yml`.

| Acao | Comando / Script | Objetivo |
| :--- | :--- | :--- |
| **Subir Stack** | `make docker-up` | Inicializa todos os 6 servicos dos perfis `core,telemetry` em background. |
| **Reiniciar Stack** | `make docker-restart` | Recria ou reinicia servicos aplicando alteracoes de configuracao ou compose. |
| **Monitorar Logs** | `make docker-logs` | Acompanha os logs estruturados dos containers em tempo real. |
| **Smoke Test** | `infra/docker/sh/docker-smoke.sh` | Valida conectividade, endpoints ativos e readiness real dos containers. |
| **Auditoria QA** | `scripts/operations/qa/docker.py` | Verifica contratos do `docker-compose.yml`, politicas de hardening e healthchecks. |

---

## 2. Hardening e Conformidade CloudOps

Toda alteracao em `infra/docker/docker-compose.yml` deve ser auditada contra os controles abaixo:

- **Isolamento de Rede:** Binds de porta estritamente restritos a `127.0.0.1` (proibido expor interfaces em `0.0.0.0`).
- **Seguranca de Privilegios:** Diretivas `no-new-privileges:true` e `cap_drop: [ALL]` obrigatorias nos containers.
- **Recursos, Resiliencia e Logs:** Limites explicitos de memoria/ulimits, politica `restart: unless-stopped`, rotacao de logs (`max-size: 10m`) e `healthcheck` funcional em cada servico.
- **Higiene de Topologia:** Proibido adicionar ou reativar perfis e containers legados (`indicator`, `minio-init`).

---

## 3. Ciclo de Vida de Dados (TimescaleDB, Redis e MinIO)

- **TimescaleDB:** Executar e validar migrations SQL estritamente ordenadas (`infra/docker/sql/002..011`), hypertables e Continuous Aggregates (CRAGs) exclusivamente via `infra/docker/sh/timescale-lifecycle.sh`.
- **Redis:** Garantir persistencia AOF (Append-Only File) ativa para integridade das filas de liquidacao (`ZSET`).
- **MinIO:** Assegurar disponibilidade dos buckets configurados sem dependencia de containers de inicializacao legados.

---

## 4. Automacao Makefile, WSL e CI/CD

- **Execucao WSL Bash:** Todos os scripts em `infra/docker/sh/`, `scripts/wsl/` e `scripts/operations/` devem ser executados e validados (`bash -n`) no WSL Linux (Bash).
- **Makefile Compacto:** Manter `make help` organizado exclusivamente nas secoes **App**, **CI/CD** (Local, Pre-commit, Workflows) e **Docker**, contendo apenas comandos e descricoes objetivas em uma frase (sem metadados ou tutoriais).
- **Pipelines GitHub Actions:** Manter `.github/workflows/ci.yml` em paridade estrita com os checks locais (`make app-lint`, `make app-test`, validacoes Docker e sintaxe).

---

## 5. Criterios de Aceite (Definition of Done)

Antes de concluir qualquer tarefa de infraestrutura ou automacao, confirmar:

1. Stack `core,telemetry` operacional com todos os **6 containers** em estado `healthy`.
2. Execucao verde de `infra/docker/sh/docker-smoke.sh` e `scripts/operations/qa/docker.py`.
3. Migrations `infra/docker/sql/002..011` aplicadas de forma idempotente via `timescale-lifecycle.sh`.
4. Arquivos `.md` e `.mdc` impactados atualizados (`aether-surface-sync`) e zero emojis nos artefatos alterados.