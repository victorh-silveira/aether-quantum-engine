# ==============================================================================
#                 AETHER QUANTUM ENGINE - CORE MATRIX MAKEFILE
# ==============================================================================

SHELL := /bin/bash
PROJECT_TITLE := AETHER QUANTUM ENGINE
APP_DIR := .
CONDA_ENV ?= deriv-api
LAYA_SETTINGS ?= config/settings.json

RESOLVE_PY := $(shell bash linters/git-hooks/bin/resolve_conda_python.sh 2>/dev/null || echo python)
PYTHON := $(RESOLVE_PY)
INDICATOR_PYTHON ?= $(PYTHON)
QA_PYTHON ?= $(INDICATOR_PYTHON)
CI_PYTHON ?= $(PYTHON)
CI_WORKSPACE = $(CI_PYTHON) scripts/operations/clean_workspace.py

QUALITY_PYPROJECT := pyproject.toml
QUALITY_PYTHON_PIN := .python-version
QUALITY_CLEAN_OPTIONS := --light-clean
QUALITY_GATE_TARGETS := \
	gate-python-lint gate-python-validate gate-python-security gate-python-test gate-python-build \
	gate-docker-lint gate-docker-validate gate-docker-security gate-docker-test gate-docker-build \
	gate-shell-lint gate-shell-validate \
	gate-rust-lint gate-rust-validate gate-rust-security gate-rust-test gate-rust-build \
	gate-github-lint gate-github-validate gate-github-security gate-github-test gate-github-build \
	gate-scripts-lint gate-scripts-validate gate-scripts-security gate-scripts-test gate-scripts-build \
	gate-workflows-lint

DOCKER_DIR := infra/docker
DOCKER_PROFILES ?= core,telemetry
export DOCKER_OFFLINE ?= 0
export COMPOSE_PROFILES := $(DOCKER_PROFILES)
export AETHER_METRICS_HOST_IP ?= $(shell ip -4 route show default 2>/dev/null | awk 'NR==1 {print $$3}')
export OTEL_EXPORTER_OTLP_ENDPOINT ?=
export PYTHONUTF8 := 1
export PYTHONIOENCODING := utf-8
export WSLENV := $(if $(WSLENV),$(WSLENV):,)OTEL_EXPORTER_OTLP_ENDPOINT:AETHER_NEW_SESSION:PYTHONUTF8:PYTHONIOENCODING
DOCKER_COMPOSE := docker compose -f $(DOCKER_DIR)/docker-compose.yml --project-directory $(DOCKER_DIR) --env-file .env
DOCKER_LOGS_TAIL ?= 200
DOCKER_LOGS_SERVICES ?= aether-core-cache-redis aether-core-data-timescaledb aether-observe-metrics-prometheus aether-observe-dashboards-grafana

define docker_service_name
$(strip $(or \
	$(if $(filter redis aether-core-cache-redis,$(1)),aether-core-cache-redis),\
	$(if $(filter ts timescale timescaledb aether-core-data-timescaledb,$(1)),aether-core-data-timescaledb),\
	$(if $(filter minio aether-core-storage-minio,$(1)),aether-core-storage-minio),\
	$(if $(filter prom prometheus aether-observe-metrics-prometheus,$(1)),aether-observe-metrics-prometheus),\
	$(if $(filter grafana aether-observe-dashboards-grafana,$(1)),aether-observe-dashboards-grafana),\
	$(if $(filter tempo aether-observe-traces-tempo,$(1)),aether-observe-traces-tempo),\
	$(1)))
endef

GREEN  := \033[1;32m
YELLOW := \033[1;33m
BLUE   := \033[1;34m
CYAN   := \033[1;36m
RED    := \033[1;31m
RESET  := \033[0m

.DEFAULT_GOAL := help

.PHONY: help app-install app-run app-infra-check app-lint app-validate app-security app-test app-build app-clean \
        app-setup app-setup-wsl app-pre-commit app-pre-commit-run app-commit \
        app-workflows-lint app-rust-lint app-rust-validate app-rust-security app-rust-test app-rust-build \
        app-cuda-install app-cuda-check app-cuda-runtime-check \
        install run lint validate security test build clean pre-commit timescale-lifecycle \
        docker-up docker-down docker-restart docker-reset docker-clean docker-ps docker-logs \
        docker-smoke docker-shell docker-bash docker-hydrate docker-timescale-lifecycle docker-sanitize-run \
        ci-local ci-quality ci-commitlint ci-python ci-docker ci-shell ci-scripts ci-rust ci-github ci-workflows $(QUALITY_GATE_TARGETS)

help:
	@printf '$(BLUE)========================================================================$(RESET)\n'
	@printf '$(GREEN)  $(PROJECT_TITLE) - MENU DE AJUDA$(RESET)\n'
	@printf '$(BLUE)========================================================================$(RESET)\n'
	@printf 'Uso: $(CYAN)make <comando>$(RESET)\n'
	@printf '\n$(YELLOW)App:$(RESET)\n'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-install' 'Instala dependencias no ambiente Conda'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-run' 'Verifica CUDA e inicia o motor com o modelo Laya'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-setup' 'Instala dependencias e configura hooks Git'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-setup-wsl' 'Configura ambiente WSL do projeto'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-clean' 'Limpa caches e artefatos locais'
	@printf '\n$(YELLOW)Qualidade & CI/CD:$(RESET)\n'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-lint' 'Verifica estilo, lint e configuracoes'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-validate' 'Executa validacoes estruturais e de tipagem'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-security' 'Audita dependencias, vulnerabilidades e segredos'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-test' 'Executa testes com cobertura obrigatoria de 100%'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-build' 'Valida empacotamento e build da aplicacao'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-pre-commit' 'Instala hooks Git de validacao e commit-msg'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-pre-commit-run' 'Executa todos os hooks de qualidade e seguranca'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-commit' 'Cria commit Conventional Commits com hooks ativos'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'ci-quality' 'Executa os gates tecnicos do pre-commit e do CI'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'ci-local' 'Executa todos os gates exigidos pelo CI'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'clean-workspace' 'Executa uma etapa (ex: AREA=python STAGE=test)'
	@printf '\n$(YELLOW)GPU / Rust:$(RESET)\n'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-cuda-install' 'Instala PyTorch com CUDA e valida runtime'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'app-cuda-check' 'Executa inferencia real do Laya na GPU'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'ci-rust' 'Executa todos os gates da camada Rust'
	@printf '\n$(YELLOW)Docker:$(RESET)\n'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'docker-up' 'Sobe a stack e verifica healthchecks'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'docker-down' 'Para os containers preservando volumes'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'docker-restart' 'Reinicia servicos e aguarda healthchecks'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'docker-ps' 'Exibe estado atual dos containers'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'docker-logs' 'Exibe logs continuos (DOCKER_SERVICE=...)'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'docker-smoke' 'Executa smoke checks da stack'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'docker-shell' 'Abre shell no container (padrao: timescaledb)'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'docker-reset' 'DESTRUTIVO - limpa dados/volumes e recria stack'
	@printf '  $(GREEN)%-24s$(RESET) %s\n' 'docker-clean' 'DESTRUTIVO - remove containers e volumes'
	@printf '$(BLUE)========================================================================$(RESET)\n'

# ------------------------------------------------------------------------------
# App & Hooks
# ------------------------------------------------------------------------------
app-install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

app-infra-check:
	@$(PYTHON) -B -m tools.kill_switch status >/dev/null || (echo "ERRO: Redis/kill-switch indisponivel. Execute 'make docker-up' antes de 'make app-run'." >&2; exit 1)

app-run: app-cuda-runtime-check app-infra-check
	$(PYTHON) -B run.py

app-setup: app-install app-pre-commit

app-setup-wsl:
	bash scripts/wsl/setup.sh

app-pre-commit:
	bash linters/git-hooks/install.sh
	chmod +x linters/git-hooks/bin/resolve_conda_python.sh linters/git-hooks/bin/python

app-pre-commit-run:
	$(QA_PYTHON) -m pre_commit run --all-files -c .pre-commit-config.yaml

app-commit:
	@bash scripts/wsl/commit.sh $(ARGS)

app-workflows-lint: gate-workflows-lint
app-rust-lint: gate-rust-lint
app-rust-validate: gate-rust-validate
app-rust-security: gate-rust-security
app-rust-test: gate-rust-test
app-rust-build: gate-rust-build

app-cuda-install:
	$(PYTHON) -m pip install --upgrade -r requirements-cuda.txt
	$(PYTHON) -m pip check
	@$(MAKE) --no-print-directory app-cuda-runtime-check

app-cuda-runtime-check:
	$(PYTHON) -B -m tools.laya_cuda_check --mode runtime --settings "$(LAYA_SETTINGS)"

app-cuda-check:
	$(PYTHON) -B -m tools.laya_cuda_check --mode laya --settings "$(LAYA_SETTINGS)"

# Aliases de Compatibilidade
install: app-install
run: app-run
lint: app-lint
validate: app-validate
security: app-security
test: app-test
build: app-build
clean: app-clean
pre-commit: app-pre-commit
timescale-lifecycle: docker-timescale-lifecycle

# ------------------------------------------------------------------------------
# Docker
# ------------------------------------------------------------------------------
docker-sanitize-run:
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_banner "docker-sanitize-run · limpa checkpoints e artefatos da run anterior"'
	$(PYTHON) scripts/operations/sanitize_fresh_run.py

docker-up:
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_banner "docker-up · Aether stack (profiles: $(DOCKER_PROFILES))"'
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_step 1 5 "Host prerequisites"'
	@bash infra/docker/sh/host-prereq.sh
	@test -f .env || cp .env.example .env
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_step 2 5 "Compose up"'
	$(DOCKER_COMPOSE) up -d $(if $(filter 1,$(DOCKER_OFFLINE)),--no-build --pull never,--build)
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_step 3 5 "Healthchecks"'
	@bash infra/docker/sh/docker-wait-healthy.sh
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_step 4 5 "Timescale lifecycle + hydrate"'
	@bash infra/docker/sh/timescale-lifecycle.sh
	@bash infra/docker/sh/docker-hydrate.sh
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_step 5 5 "Smoke checks"'
	@bash infra/docker/sh/docker-smoke.sh

docker-timescale-lifecycle:
	@bash infra/docker/sh/timescale-lifecycle.sh

docker-down:
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_banner "docker-down · parando stack (volumes preservados)"'
	$(DOCKER_COMPOSE) down
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_nl'

docker-restart:
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_banner "docker-restart · recriando containers (volumes preservados)"'
	@test -f .env || cp .env.example .env
	$(DOCKER_COMPOSE) up -d --force-recreate --no-build
	@bash infra/docker/sh/docker-wait-healthy.sh
	@$(DOCKER_COMPOSE) ps

docker-reset:
	@test -f .env || cp .env.example .env
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_banner "docker-reset · ATENCAO: sanitiza run + volumes"'
	@echo -e "$(RED)  Limpando checkpoints/artefactos + volumes Redis/Timescale/MinIO; recria a stack$(RESET)"
	@echo ""
	@$(MAKE) --no-print-directory docker-sanitize-run
	$(DOCKER_COMPOSE) down --volumes --remove-orphans
	@$(MAKE) --no-print-directory docker-up

docker-clean:
	@test -f .env || cp .env.example .env
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_banner "docker-clean · ATENCAO: volumes serao apagados"'
	@echo -e "$(RED)  Removendo containers, redes e volumes (TimescaleDB/MinIO/Redis)$(RESET)"
	@echo ""
	$(DOCKER_COMPOSE) down --volumes --remove-orphans
	@echo ""
	@$(DOCKER_COMPOSE) ps
	@$(MAKE) --no-print-directory app-clean

docker-hydrate:
	@bash infra/docker/sh/docker-hydrate.sh

docker-smoke:
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_banner "docker-smoke"'
	@bash infra/docker/sh/docker-smoke.sh

docker-ps:
	$(DOCKER_COMPOSE) ps

docker-logs:
	$(DOCKER_COMPOSE) logs -f --tail=$(DOCKER_LOGS_TAIL) $(if $(DOCKER_SERVICE),$(call docker_service_name,$(DOCKER_SERVICE)),$(DOCKER_LOGS_SERVICES))

docker-shell:
	$(DOCKER_COMPOSE) exec -it $(call docker_service_name,$(or $(DOCKER_SERVICE),aether-core-data-timescaledb)) sh -c 'if [ -x /bin/bash ]; then exec /bin/bash; else exec /bin/sh; fi'

docker-bash: docker-shell

# ------------------------------------------------------------------------------
# Quality Matrix & CI Gates
# ------------------------------------------------------------------------------
include linters/quality.mk

$(filter gate-shell-% gate-scripts-% gate-github-% gate-rust-% gate-docker-%,$(QUALITY_GATE_TARGETS)): CI_PYTHON = python3

COMMITLINT = npx --yes -p @commitlint/cli -p @commitlint/config-conventional commitlint --config linters/commitlint.config.mjs

ci-commitlint:
	@set -eo pipefail; if [[ "$$COMMITLINT_PR_TITLE" == 1 ]]; then \
		IFS= read -r title; \
		message=$$(mktemp .commitlint-pr-XXXXXX); \
		trap 'rm -f -- "$$message"' EXIT; \
		printf '%s\n\n%s\n' "$$title" "Validação do assunto do pull request." > "$$message"; \
		$(COMMITLINT) --edit "$$message"; \
	elif [[ "$$COMMITLINT_STDIN" == 1 ]]; then \
		$(COMMITLINT) --verbose; \
	elif [[ -n "$$COMMIT_BASE" ]]; then \
		$(COMMITLINT) --from "$$COMMIT_BASE" --to HEAD --verbose; \
	else \
		$(COMMITLINT) --last --verbose; \
	fi

ci-python: quality-parity
	+@set -e; for gate in gate-python-lint gate-python-validate gate-python-security gate-python-test gate-python-build; do \
		$(MAKE) --no-print-directory "$$gate"; \
	done

ci-docker:
	+@set -e; for gate in gate-docker-lint gate-docker-validate gate-docker-security gate-docker-test gate-docker-build; do \
		$(MAKE) --no-print-directory "$$gate"; \
	done

ci-shell:
	+@set -e; for gate in gate-shell-lint gate-shell-validate; do \
		$(MAKE) --no-print-directory "$$gate"; \
	done

ci-rust:
	+@set -e; for gate in gate-rust-lint gate-rust-validate gate-rust-security gate-rust-test gate-rust-build; do \
		$(MAKE) --no-print-directory "$$gate"; \
	done

ci-workflows:
	+@set -e; for gate in gate-workflows-lint; do \
		$(MAKE) --no-print-directory "$$gate"; \
	done

gate-python-lint: quality-python-version
	$(CI_WORKSPACE) --area python --stage lint
	$(CI_WORKSPACE) --area python --stage lint --config-text json
	$(CI_WORKSPACE) --area python --stage lint --config-text yaml

gate-python-validate: quality-python-version
	$(CI_WORKSPACE) --area python --stage validate
	$(CI_WORKSPACE) --area python --stage validate --config-text json
	$(CI_WORKSPACE) --area python --stage validate --config-text yaml

gate-python-security: quality-python-version
	$(CI_WORKSPACE) --area python --stage security

gate-python-test: quality-python-version
	$(CI_WORKSPACE) --area python --stage test --coverage-fail-under 100
	$(CI_WORKSPACE) --area python --stage test --config-text json
	$(CI_WORKSPACE) --area python --stage test --config-text yaml

gate-python-build: quality-python-version
	$(CI_WORKSPACE) --area python --stage build

gate-docker-lint:
	$(CI_WORKSPACE) --area docker --stage lint

gate-docker-validate:
	$(CI_WORKSPACE) --area docker --stage validate

gate-docker-security:
	$(CI_WORKSPACE) --area docker --stage security

gate-docker-test:
	$(CI_WORKSPACE) --area docker --stage test

gate-docker-build:
	$(CI_WORKSPACE) --area docker --stage build

gate-shell-lint:
	$(CI_WORKSPACE) --area shell --stage lint

gate-shell-validate:
	$(CI_WORKSPACE) --area shell --stage validate

gate-rust-lint:
	$(CI_WORKSPACE) --area rust --stage lint

gate-rust-validate:
	$(CI_WORKSPACE) --area rust --stage validate

gate-rust-security:
	$(CI_WORKSPACE) --area rust --stage security

gate-rust-test:
	$(CI_WORKSPACE) --area rust --stage test

gate-rust-build:
	$(CI_WORKSPACE) --area rust --stage build

gate-workflows-lint: CI_PYTHON := python3
gate-workflows-lint:
	$(CI_WORKSPACE) --area workflows --stage lint

gate-github-lint:
	$(CI_WORKSPACE) --area github --stage lint

gate-github-validate:
	$(CI_WORKSPACE) --area github --stage validate

gate-github-security:
	$(CI_WORKSPACE) --area github --stage security

gate-github-test:
	$(CI_WORKSPACE) --area github --stage test

gate-github-build:
	$(CI_WORKSPACE) --area github --stage build

gate-scripts-lint:
	$(CI_WORKSPACE) --area scripts --stage lint

gate-scripts-validate:
	$(CI_WORKSPACE) --area scripts --stage validate

gate-scripts-security:
	$(CI_WORKSPACE) --area scripts --stage security

gate-scripts-test:
	$(CI_WORKSPACE) --area scripts --stage test

gate-scripts-build:
	$(CI_WORKSPACE) --area scripts --stage build

ci-github:
	+@set -e; for gate in gate-github-lint gate-github-validate gate-github-security gate-github-test gate-github-build; do \
		$(MAKE) --no-print-directory "$$gate"; \
	done

ci-scripts:
	+@set -e; for gate in gate-scripts-lint gate-scripts-validate gate-scripts-security gate-scripts-test gate-scripts-build; do \
		$(MAKE) --no-print-directory "$$gate"; \
	done

ci-local: ci-commitlint ci-python ci-docker ci-shell ci-rust ci-workflows
ci-quality: ci-python ci-docker ci-shell ci-rust ci-workflows
