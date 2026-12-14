# Arquitetura sênior — host Python 3.13, DDD/hexagonal, ML e infra híbrida

Doutrina de engenharia do **Aether Quantum Engine**. Runtime operacional (símbolo, M5, Kelly, gates) permanece em [`llm-trading-doctrine.md`](llm-trading-doctrine.md) e `config/settings.json`. Internals CPython 3.13: [`engineering-python-313-runtime.md`](engineering-python-313-runtime.md). Visão de pipeline: [`arquitetura.md`](arquitetura.md).

## 1. Princípio de implantação

O motor (`run.py` / `python -m src.application.services.orchestrator.train_cli`) roda **direto no host** (WSL Linux / Conda `deriv-api`, Python **3.13.18**, build **com GIL**) para:

- evitar sobrecarga de virtualização de rede no hot path;
- acesso direto a drivers **NVIDIA/CUDA** no host;
- manter o event loop asyncio próximo do WebSocket Deriv.

Sidecars (Redis, TimescaleDB, MinIO, meta `:8005`, loss `:8006`) ficam em Docker profiles `core,ml` com binds `127.0.0.1`.

## 2. Camadas DDD / hexagonal

```
                    ┌─────────────────────────┐
                    │ Presentation / Inbound  │
                    │ (WS Deriv, Rich UI CLI) │
                    └────────────┬────────────┘
                                 │
                                 ▼
                     ┌───────────────────────┐
                     │   Application Layer   │
                     │  (Trading/Orchestr.)  │
                     └─────┬───────────┬─────┘
                           │           │
         ┌─────────────────┘           └─────────────────┐
         ▼                                               ▼
┌──────────────────┐                           ┌───────────────────┐
│   Domain Layer   │                           │ Outbound Ports    │
│  (Pure Entities, │                           │ (Interfaces: DB,  │
│ Value Objects,   │                           │  ML Models, WS)   │
│ Invariants, Risk)│                           └─────────┬─────────┘
└──────────────────┘                                     │
                                                         ▼
                                               ┌───────────────────┐
                                               │   Infrastructure  │
                                               │ (asyncpg, Polars, │
                                               │ Redis, Sidecars)  │
                                               └───────────────────┘
```

| Camada | Pasta | Contrato |
|--------|-------|----------|
| Presentation / inbound | `presentation/`, bootstrap WS | Rich CLI, composition root, logs semânticos |
| Application | `application/services/` | Orquestra ciclo, consulta domínio, invoca modelos via ports |
| Domain | `domain/` | Entidades/VOs/invariantes/risco **sem I/O** |
| Outbound ports | Protocols na application | Contratos DB, state, ML, market |
| Infrastructure | `infrastructure/`, `infra/docker/` | Adapters: asyncpg, Redis, MinIO, httpx, websockets, sidecars |

**Domain puro:** não importa application nem infrastructure. Preferir dataclasses imutáveis / `__slots__` onde o hot path exigir. Kelly, Soft Recovery e invariantes matemáticas vivem no domínio.

**Application:** pipeline reativo — consome ticks/barras, consulta domínio, inferência, despacha ordens só via ports abstratas.

## 3. Asyncio e event loop (Python 3.13)

- Não bloquear o loop principal com inferência PyTorch/CUDA nem transformações pesadas NumPy/Polars: delegar a `asyncio.to_thread` / `ThreadPoolExecutor` / subprocesso dedicado.
- Hot path live: `predict_symbol_decision_async` chama `eager_local_predict` via `asyncio.to_thread`.
- Preferir `torch.inference_mode()` / `no_grad`, tensores pré-alocados; avaliar `torch.compile(mode="reduce-overhead")` e `pin_memory()` sem travar o runtime.
- Estruturar tarefas com `asyncio.TaskGroup`, tratamento estrito de `CancelledError` e shutdown gracioso de conexões WS/HTTP.
- Circuit-breakers de processo: latência/SLA ou taxa de perdas acima do limiar → modo defensivo (rejeitar novas posições; drenar existentes). Stop-win / `EXEC_PAUSE` e gates de execução são a válvula operacional SSOT.
- SSOT JSON: I/O em [`src/shared/settings_io.py`](../src/shared/settings_io.py); parsers fail-closed em `domain/config_knobs.py` (sem `path.open` no domínio).

## 4. Host / WSL / CUDA (DevOps)

- `.wslconfig`: memória estrita, swap adequado, processors fixados quando necessário.
- Afinidade de CPU (`taskset` / `numactl`) para isolar cores do motor asyncio.
- Alinhar driver NVIDIA do Windows host com libs CUDA do Conda/WSL (`libcuda.so`) sem conflito de bibliotecas dinâmicas.
- Segredos Deriv/MinIO só via env / secret store local — nunca em manifests Conda, commits ou docs.

## 5. Inferencia Laya System 1 (CUDA Host)

| Papel | Onde | Contrato |
|-------|------|----------|
| Decisao binaria Laya (`convaiinnovations/laya`) | Host PyTorch CUDA (`vegaml=False`) | Batch 1, `torch.inference_mode()` via `asyncio.to_thread`, sem fine-tuning local |
| Filtros operacionais (`skip_policy`) | `src/domain/services/laya_skip_policy.py` | Knobs SSOT em `config/settings.json`; sem alterar probabilidades do modelo |
| Warmup CUDA | `LayaDecisionAdapter.warmup()` | Pre-aquece kernels no boot antes do primeiro fechamento M5 |

- Nao rodar sidecars HTTP de inferencia no caminho critico; toda decisao `CALL`/`PUT` ocorre no host com buffer M5 fechado (`>= 51` barras) e validacao anti-truncamento (`LAYA_CONTEXT`).

## 6. Dados: Polars SSOT + NumPy

- **Proibido** pandas / `to_pandas` / dual-stack.
- Preferir LazyFrame para features em janela; materializar só na borda tensorial.
- Conversão controlada Polars → NumPy → torch; buffers circulares para ticks (não recriar DataFrame a cada tick).
- Tipagem numérica enxuta (Float32 quando suficiente).
- Runtime: `POLARS_MAX_THREADS` para não monopolizar núcleos vs event loop.
- Observar RSS do processo em sessões longas (anti OOM).

## 7. Mercado: websockets + httpx

- Heartbeat WS de protocolo: `ping_interval=20` / `ping_timeout=10` + `max_size=4 MiB` (defaults em `websocket_connect`; ver [`engineering-python-deps.md`](engineering-python-deps.md)).
- Heartbeat de aplicacao Deriv (`{"ping": 1}`) permanece no `WebSocketManager`.
- Reconexao com backoff + jitter e re-subscribe atomico.
- httpx: singleton por event loop para meta/loss; nunca `AsyncClient()` por request.
- Backpressure: preferir estado mais recente (lossy em ticks intermediários) se a fila acumular.
- REST Deriv: retries idempotentes, rate-limit por headers; auth híbrida PAT+OTP.
- Kernel TCP keep-alive para detectar link silencioso antes do timeout de aplicação.

## 8. Infra Docker local

Ver [`infra-docker.md`](infra-docker.md) e SSOT CloudOps [`engineering-devops-cloudops-senior.md`](engineering-devops-cloudops-senior.md).

| Serviço | Uso sênior Aether |
|---------|-------------------|
| Redis 7.4 | Settlement SSOT **ZSET** `settlement:queue:priority`; AOF `everysec`; `maxmemory` + `noeviction`; `io-threads` |
| TimescaleDB / PG 16 | Hypertables chunk **1 day**, compressão, retenção; CRAG `candle_m5` analytics; `asyncpg` em lote |
| MinIO | Bucket `dl-models` para armazenamento S3 local de artefatos |
| Prometheus + Grafana + Tempo | Scrape `:9100/metrics` + `/metrics/exemplars`, OTLP HTTP `:4318`, correlacao 3-vias |

Compose: `mem_limit`/`cpus` + `mem_swappiness: 0`; healthchecks; `depends_on: service_healthy`; Make wait-healthy. Host: `vm.overcommit_memory=1`.

## 9. QA, segurança e observabilidade

| Prática | Dev | DevOps / SRE |
|---------|-----|--------------|
| pre-commit | Ruff + JSON/YAML no job Python + Docker + Shell + limpeza; bloquear artefatos grandes (`.pt` / `.parquet`) | Hooks versionados no repo |
| Ruff | Substitui Black/Flake8/isort; regras estritas | Gate rápido antes dos testes |
| pytest | Cobertura **100%** linhas/branches em `app/src`; domain sem I/O | CI fail-closed; espelho DDD |
| Bandit / pip-audit | Evitar deserialização insegura de origens não confiáveis | Bloquear CVE HIGH/CRITICAL |
| Rich | UI de terminal; não bloquear o loop | Daemon/CI: sem ANSI; logs estruturados |

Detalhes de gates: [`engineering-standards.md`](engineering-standards.md). Logging: [`engineering-observability.md`](engineering-observability.md).

## 10. Nunca

- Colocar I/O ou imports de infra no `domain/`
- Bloquear o event loop com CUDA/Polars pesado no hot path
- Expor portas Docker fora de `127.0.0.1`
- Commitar tokens Deriv / credenciais MinIO
- Introduzir pandas ou segunda lib de DataFrame
- Afrouxar cobertura 100% ou limite de 300 linhas para “passar o hook”
- Substituir a fila ZSET de settlement sem mandato e migração testada

## Referências

- Skills globais `ddd-hexagonal-architect` e `python-pro`
- Rule: `aether-architecture-senior.mdc`
- Contrato cross-repo: [`../prompt-model.md`](../prompt-model.md)
- Infra: [`infra-docker.md`](infra-docker.md) + [`engineering-devops-cloudops-senior.md`](engineering-devops-cloudops-senior.md) + skills globais `docker-management` e `postgresql-optimization`
- Estrategia Laya e modelos: [`strategy-laya.md`](strategy-laya.md) + [`arquitetura.md`](arquitetura.md) + regra `aether-laya-decision.mdc`
- Deriv: [`deriv-api-aether.md`](deriv-api-aether.md) + regra `aether-orchestrator-infra.mdc`
