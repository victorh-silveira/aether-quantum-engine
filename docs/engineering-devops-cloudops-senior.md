# DevOps & CloudOps Sênior — Aether Quantum Engine

SSOT técnico da stack híbrida local: motor no **host** (WSL/Conda, Python 3.13); um Compose para os perfis `core,telemetry`, com Redis, TimescaleDB, MinIO, Prometheus, Grafana e Tempo compartilhados. Ops do dia a dia: [`infra-docker.md`](infra-docker.md). Arquitetura de camadas: [`engineering-architecture-senior.md`](engineering-architecture-senior.md). Runtime CPython: [`engineering-python-313-runtime.md`](engineering-python-313-runtime.md).

## 1. Docker e Compose

### Isolamento e Hardening (6 containers)

- Imagens oficiais pinadas com `pull_policy: build` e `cap_drop: [ALL]` nos servicos aplicaveis.
- `ulimits.nofile` e `security_opt: [no-new-privileges:true]` em todos os servicos.

### Recursos e isolamento

- Compose **sem Swarm**: usar `mem_limit` / `cpus` (efetivos). Não depender de `deploy.resources`.
- `mem_swappiness: 0` nos containers para preferir contenção de heap antes de swap WSL.
- Exit **137** → checar OOM (`dmesg`) e limites cgroup.
- `security_opt: [no-new-privileges:true]`.

### Rede e health

- Binds: `127.0.0.1:6379|5432|9000|9001|9090|3000|3200|4318`.
- `depends_on` + `condition: service_healthy` (Grafana depende de Prometheus, TimescaleDB e Tempo).
- Make `docker-wait-healthy` permanece rede de segurança.
- Host: `infra/docker/sh/host-prereq.sh` aplica `vm.overcommit_memory=1` (fork/COW Redis).

## 2. MinIO (SNSD)

- Single-node single-drive local (portas 9000/9001) com `MINIO_PROMETHEUS_AUTH_TYPE=public`.
- Bucket SSOT: **`dl-models`** (`config/settings.json`).
- Imagens S3: `pgsty/minio` (fork community; Docker Hub `minio/minio` sem pull publico apos archive upstream).
- Consumidor valida integridade (ETag/MD5) antes de carregar artefato em memória.
- Segredos só via env (`.env`); least privilege nas keys de app quando aplicável.

## 3. Redis 7.4.2 Alpine

| Knob | Valor |
|------|--------|
| AOF | `appendonly yes` + `appendfsync everysec` |
| RDB | `save ""` (desligado) |
| `maxmemory` | `200mb` (headroom sob `mem_limit: 256m`) |
| `maxmemory-policy` | **`noeviction`** (falha explícita; sem drop silencioso da fila) |
| `io-threads` | `2` + `io-threads-do-reads yes` |

Settlement SSOT: ZSET **`settlement:queue:priority`**. **Proibido** migrar para Redis Streams/listas sem mandato explícito + migração testada.

Diagnóstico: `redis-cli info memory`, `slowlog get 10`.

## 4. TimescaleDB 2.28.2 (PG 16)

| Item | SSOT |
|------|------|
| Chunk | **1 day** (`ticks`, `ohlc_bars`) |
| Tuning (container 1g) | `shared_buffers=256MB`, `work_mem=16MB`, `checkpoint_completion_target=0.95` |
| Compressão | `segmentby=symbol,granularity` (ohlc), `symbol` (ticks), `orderby=time DESC, epoch DESC` (ohlc) / `time DESC` (ticks), policy **7 days** |
| Retenção ticks | **30 days** |
| CRAG M5 | view `candle_m5` (analytics/ingest) — **não** substitui candles live Deriv |

`synchronous_commit=off` **não** é default; só trade-off experimental documentado para ticks, nunca para estado de settlement.

Diagnóstico idle-in-txn:

```sql
SELECT pid, now() - state_change AS duration, query
FROM pg_stat_activity
WHERE state = 'idle in transaction'
  AND (now() - state_change) > interval '5 seconds';
```

## 5. Matriz de triagem rápida

| Sintoma | Checar |
|---------|--------|
| Latência ticks | Redis slowlog; locks PG; MTU WSL |
| Contêiner morto | exit 137 / OOM; chunk Timescale vs RAM |
| CPU 100% sidecar | `OMP_NUM_THREADS`; loop Uvicorn; GIL/inferência |
| SETTLE estagnado | ZSET `settlement:queue:priority`; skill settlement |

## Anti-padrões

- Expor portas em `0.0.0.0` no host
- CMD shell-form engolindo SIGTERM
- `allkeys-lru` / eviction cega no Redis de settlement
- Trocar ZSET por Streams “por performance”
- Rewire do orquestrador para ler só CRAG (Deriv permanece SSOT de candle live)
- Dependência de `deploy.resources` fora de Swarm

## Paths

- `infra/docker/docker-compose.yml`
- `infra/docker/config/redis.conf`
- `infra/docker/sh/minio-init.sh`
- `infra/docker/sql/003_init-timescale.sql` / `004_timescale-lifecycle.sql` / `005_timescale_crags.sql`
- `infra/docker/meta-classifier/Dockerfile` / `loss-classifier/Dockerfile` / `ml_common/`
- Skills globais `docker-management`, `postgres-ops` e `github-actions`
- Rule: `aether-infra.mdc`

Preserve o volume Redis entre execuções para reter o Recovery e o histórico por conta. A variável de troca explícita `AETHER_NEW_SESSION` é pontual e não deve ser fixada em serviços ou arquivos de ambiente.
