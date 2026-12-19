#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
source "${SCRIPT_DIR}/docker-ui.sh"
source "${SCRIPT_DIR}/compose-lib.sh"

if [ ! -f "${REPO_ROOT}/infra/docker/docker-compose.yml" ]; then
  echo "timescale-lifecycle: execute a partir da raiz do repositorio" >&2
  exit 1
fi

cd "${REPO_ROOT}"

if [ ! -f .env ]; then
  echo "timescale-lifecycle: arquivo .env ausente na raiz" >&2
  exit 1
fi

mapfile -t COMPOSE_FLAGS < <(compose_args)
COMPOSE=(docker compose "${COMPOSE_FLAGS[@]}")

printf '  %sTimescale lifecycle%s\n' "${DOCKER_UI_BOLD}" "${DOCKER_UI_RESET}"
docker_ui_nl

up_flags=()
if [ "${DOCKER_OFFLINE:-0}" = 1 ]; then
  up_flags+=(--no-build --pull never)
fi
"${COMPOSE[@]}" up -d "${up_flags[@]}" aether-core-data-timescaledb

ready=0
for _ in $(seq 1 40); do
  if "${COMPOSE[@]}" exec -T aether-core-data-timescaledb sh -c 'pg_isready -U "$POSTGRES_USER" -d "$POSTGRES_DB"' >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done

if [ "$ready" -ne 1 ]; then
  docker_ui_fail "TimescaleDB" "pg_isready timeout"
  exit 1
fi

"${COMPOSE[@]}" exec -T -e PGOPTIONS='-c client_min_messages=warning' aether-core-data-timescaledb sh -c \
  'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -f /docker-scripts/004_timescale-lifecycle.sql >/dev/null'

docker_ui_ok "compressao/retencao"

"${COMPOSE[@]}" exec -T -e PGOPTIONS='-c client_min_messages=warning' aether-core-data-timescaledb sh -c \
  'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -f /docker-scripts/005_timescale_crags.sql >/dev/null'

docker_ui_ok "continuous aggregates M5"

"${COMPOSE[@]}" exec -T -e PGOPTIONS='-c client_min_messages=warning' aether-core-data-timescaledb sh -c \
  'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -f /docker-scripts/006_contract_executions.sql >/dev/null'

docker_ui_ok "auditoria de contratos"

"${COMPOSE[@]}" exec -T -e PGOPTIONS='-c client_min_messages=warning' aether-core-data-timescaledb sh -c \
  'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -f /docker-scripts/007_contract_executions_resilience.sql >/dev/null'

docker_ui_ok "resiliencia de auditoria"
"${COMPOSE[@]}" exec -T -e PGOPTIONS='-c client_min_messages=warning' aether-core-data-timescaledb sh -c \
  'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -f /docker-scripts/008_contract_model_attribution.sql >/dev/null'

docker_ui_ok "atribuicao por modelo"
"${COMPOSE[@]}" exec -T -e PGOPTIONS='-c client_min_messages=warning' aether-core-data-timescaledb sh -c \
  'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -f /docker-scripts/009_contract_label_audit_m5.sql >/dev/null'

docker_ui_ok "auditoria Rise/Fall M5"

"${COMPOSE[@]}" exec -T -e PGOPTIONS='-c client_min_messages=warning' aether-core-data-timescaledb sh -c \
  'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -f /docker-scripts/011_laya_v6_audit_and_cleanup.sql >/dev/null'

docker_ui_ok "saneamento SQL Laya v6.0.0"
"${COMPOSE[@]}" exec -T -e PGOPTIONS='-c client_min_messages=warning' aether-core-data-timescaledb sh -c \
  'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -f /docker-scripts/012_laya_contract_labels.sql >/dev/null'

docker_ui_ok "auditoria de rotulos contratuais Laya"
"${COMPOSE[@]}" exec -T -e PGOPTIONS='-c client_min_messages=warning' aether-core-data-timescaledb sh -c \
  'psql -q -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -f /docker-scripts/013_laya_m1_contract_audit.sql >/dev/null'

docker_ui_ok "auditoria Rise/Fall M1"
docker_ui_nl
