# ==============================================================================
#                 AETHER QUANTUM ENGINE - CORE MATRIX MAKEFILE
# ==============================================================================

SHELL := /bin/bash
APP_DIR=.
CONDA_ENV ?= deriv-api
DOCKER_DIR=infra/docker
DOCKER_PROFILES ?= core,telemetry
export DOCKER_OFFLINE ?= 0
export COMPOSE_PROFILES := $(DOCKER_PROFILES)
export AETHER_METRICS_HOST_IP ?= $(shell ip -4 route show default 2>/dev/null | awk 'NR==1 {print $$3}')
export OTEL_EXPORTER_OTLP_ENDPOINT ?= http://127.0.0.1:4318
export WSLENV := $(if $(WSLENV),$(WSLENV):,)OTEL_EXPORTER_OTLP_ENDPOINT
DOCKER_COMPOSE=docker compose -f $(DOCKER_DIR)/docker-compose.yml --project-directory $(DOCKER_DIR) --env-file .env
DOCKER_LOGS_TAIL ?= 200
DOCKER_LOGS_SERVICES ?= aether-core-cache-redis aether-core-data-timescaledb aether-core-storage-minio aether-observe-metrics-prometheus aether-observe-dashboards-grafana aether-observe-traces-tempo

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

RESOLVE_PY := $(shell bash linters/git-hooks/bin/resolve_conda_python.sh 2>/dev/null || echo python)
PYTHON := $(RESOLVE_PY)
INDICATOR_PYTHON ?= $(PYTHON)
QA_PYTHON ?= $(INDICATOR_PYTHON)
LAYA_SETTINGS ?= config/settings.json

GREEN  := \033[1;32m
YELLOW := \033[1;33m
BLUE   := \033[1;34m
CYAN   := \033[1;36m
RED    := \033[1;31m
RESET  := \033[0m

.DEFAULT_GOAL := help

.PHONY: app-run app-test app-lint app-workflows-lint app-validate app-security app-build app-clean app-install \
	app-rust-lint app-rust-validate app-rust-security app-rust-test app-rust-build \
	app-cuda-install app-cuda-check app-cuda-runtime-check \
	app-pre-commit app-pre-commit-run app-commit app-setup-wsl help docker-up docker-down \
	docker-restart docker-reset docker-clean docker-ps docker-logs \
	docker-smoke docker-bash docker-hydrate docker-timescale-lifecycle docker-sanitize-run lint test


define help_command
@printf '    $(GREEN)%-28s$(RESET) %s\n' '$(1)' '$(2)'
endef

define help_subcategory
@printf '\n  $(CYAN)%s$(RESET)\n' '$(1)'
endef

help:
	@echo "  ci-quality               - Executa os gates técnicos do pre-commit e do CI"
	@echo "  ci-local                 - Executa todos os gates exigidos pelo CI"
	@echo "  clean-workspace          - Executa uma etapa, por exemplo AREA=python STAGE=test"
	@printf '$(BLUE)========================================================================$(RESET)\n'
	@printf '$(GREEN)AETHER QUANTUM ENGINE - MENU DE AJUDA$(RESET)\n'
	@printf '$(BLUE)========================================================================$(RESET)\n'
	@printf '\n$(YELLOW)APP$(RESET)\n'
	$(call help_command,app-install,Instala dependencias do projeto no ambiente Conda)
	$(call help_command,app-cuda-install,Instala PyTorch com CUDA e verifica o acesso a GPU)
	$(call help_command,app-cuda-check,Executa inferencia real do Laya na GPU sem enviar ordens)
	$(call help_command,app-run,Verifica CUDA e inicia o motor com o modelo base Laya)
	@printf '\n$(YELLOW)CI/CD$(RESET)\n'
	$(call help_subcategory,Local)
	$(call help_command,app-lint,Verifica estilo e qualidade de codigo e configuracoes)
	$(call help_command,app-test,Executa a suite de testes com cobertura obrigatoria de 100%)
	$(call help_command,app-security,Audita dependencias e verifica vulnerabilidades e segredos)
	$(call help_subcategory,Pre-commit)
	$(call help_command,app-pre-commit,Instala os hooks Git de validacao e padrao de commit)
	$(call help_command,app-pre-commit-run,Executa todos os hooks de qualidade e seguranca do projeto)
	$(call help_command,app-commit,Cria commit Conventional Commits em PT-BR com os hooks ativos)
	$(call help_subcategory,Workflows)
	$(call help_command,app-workflows-lint,Valida a sintaxe e a estrutura dos workflows do GitHub Actions)
	@printf '\n$(YELLOW)DOCKER$(RESET)\n'
	$(call help_command,docker-up,Sobe a stack e verifica a saude dos servicos)
	$(call help_command,docker-down,Para os containers preservando os dados e volumes)
	$(call help_command,docker-restart,Reinicia os servicos e aguarda os healthchecks)
	$(call help_command,docker-ps,Exibe o estado atual dos containers da stack)
	$(call help_command,docker-logs,Exibe logs continuos dos servicos com filtro por DOCKER_SERVICE)
	$(call help_command,docker-reset,DESTRUTIVO - apaga dados e artefatos e recria a stack)
	$(call help_command,docker-clean,DESTRUTIVO - remove containers e volumes persistidos)
	@printf '$(BLUE)========================================================================$(RESET)\n'

# ------------------------------------------------------------------------------
# App Targets
# ------------------------------------------------------------------------------

app-install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt -r requirements-dev.txt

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
	$(PYTHON) -m tools.laya_cuda_check --mode runtime --settings "$(LAYA_SETTINGS)"

app-cuda-check:
	$(PYTHON) -m tools.laya_cuda_check --mode laya --settings "$(LAYA_SETTINGS)"

app-run: app-cuda-runtime-check
	$(PYTHON) run.py

app-pre-commit:
	bash linters/git-hooks/install.sh
	chmod +x linters/git-hooks/bin/resolve_conda_python.sh linters/git-hooks/bin/python

app-pre-commit-run:
	$(QA_PYTHON) -m pre_commit run --all-files -c .pre-commit-config.yaml

app-commit:
	@bash scripts/wsl/commit.sh $(ARGS)

app-setup-wsl:
	bash scripts/wsl/setup.sh

# ------------------------------------------------------------------------------
# Docker Targets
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

docker-hydrate:
	@bash infra/docker/sh/docker-hydrate.sh

docker-smoke:
	@bash -c 'source infra/docker/sh/docker-ui.sh; docker_ui_banner "docker-smoke"'
	@bash infra/docker/sh/docker-smoke.sh

docker-ps:
	$(DOCKER_COMPOSE) ps

docker-logs:
	$(DOCKER_COMPOSE) logs -f --tail=$(DOCKER_LOGS_TAIL) $(if $(DOCKER_SERVICE),$(call docker_service_name,$(DOCKER_SERVICE)),$(DOCKER_LOGS_SERVICES))

docker-bash:
	$(DOCKER_COMPOSE) exec -it $(call docker_service_name,$(or $(DOCKER_SERVICE),aether-core-data-timescaledb)) sh -c 'if [ -x /bin/bash ]; then exec /bin/bash; else exec /bin/sh; fi'

# ------------------------------------------------------------------------------
# Aliases de Compatibilidade
# ------------------------------------------------------------------------------
pre-commit: app-pre-commit
timescale-lifecycle: docker-timescale-lifecycle
lint: app-lint
test: app-test

CI_PYTHON ?= $(PYTHON)
CI_WORKSPACE = $(CI_PYTHON) scripts/operations/clean_workspace.py
QUALITY_PYPROJECT := pyproject.toml
QUALITY_PYTHON_PIN := .python-version
QUALITY_GATE_TARGETS := gate-python-lint gate-python-validate gate-python-security gate-python-test gate-python-build gate-docker-lint gate-docker-validate gate-docker-security gate-docker-test gate-docker-build gate-shell-lint gate-shell-validate gate-rust-lint gate-rust-validate gate-rust-security gate-rust-test gate-rust-build gate-workflows-lint
QUALITY_CLEAN_OPTIONS := --light-clean
include linters/quality.mk

$(filter gate-shell-% gate-rust-% gate-docker-%,$(QUALITY_GATE_TARGETS)): CI_PYTHON = python3

COMMITLINT = npx --yes -p @commitlint/cli -p @commitlint/config-conventional commitlint --config linters/commitlint.config.mjs

ci-commitlint:
	@set -eo pipefail; if [[ "$$COMMITLINT_PR_TITLE" == 1 ]]; then \
		IFS= read -r title; \
		message=$$(mktemp .commitlint-pr-XXXXXX); \
		trap 'rm -f -- "$$message"' EXIT; \
		printf '%s\n\n%s\n' "$$title" "Validação do assunto do pull request." > "$$message"; \
		$(COMMITLINT) --edit "$$message"; \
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

gate-workflows-lint:
	actionlint .github/workflows/ci.yml

.PHONY: ci-local ci-quality ci-commitlint ci-python ci-docker ci-shell ci-rust ci-workflows $(QUALITY_GATE_TARGETS)
ci-local: ci-commitlint ci-python ci-docker ci-shell ci-rust ci-workflows
ci-quality: ci-python ci-docker ci-shell ci-rust ci-workflows
