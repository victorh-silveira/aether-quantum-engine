---
name: aether-devops-cloudops
description: "Operacao Docker Compose (6 containers), hardening, SQL TimescaleDB, Makefile e workflows CI/CD."
---

# Skill: DevOps & CloudOps Senior

## Operacao da Stack Docker (`core,telemetry`)
1. Subir ou reiniciar stack: `make docker-up` / `make docker-restart`.
2. Acompanhar logs em tempo real: `make docker-logs`.
3. Validar contratos de compose, hardening e healthchecks: `infra/docker/sh/docker-smoke.sh` e `scripts/operations/qa/docker.py`.

## Manutencao de Dados e CI/CD
- **TimescaleDB:** Migrations em `infra/docker/sql/002..011` aplicadas por `infra/docker/sh/timescale-lifecycle.sh`.
- **Hardening:** Verificar binds `127.0.0.1`, `no-new-privileges:true`, `cap_drop: [ALL]` e rotacao `10m` em `infra/docker/docker-compose.yml`.
- **CI/CD & Makefile:** Manter ajuda compacta em `Makefile` (`App`, `CI/CD`, `Docker`) e workflows em `.github/workflows/ci.yml`.
