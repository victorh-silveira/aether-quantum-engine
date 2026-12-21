# Dependencias Python (SSOT sênior)

## PyTorch CUDA no host Laya

O host usa CPython 3.13 e PyTorch 2.15.0. `make app-cuda-install` instala `torch==2.15.0+cu132` a partir do indice oficial fixado em requirements-cuda.txt, incluindo runtime CUDA 13.2. O driver NVIDIA deve estar acessivel ao host Windows usado pelo Python Conda, mesmo que os comandos sejam disparados pelo WSL.

Validar com `make app-cuda-check` (tensor e Laya na GPU) e `make app-cuda-runtime-check` (CUDA runtime). `make app-run` verifica CUDA antes de iniciar o motor com o modelo base `convaiinnovations/laya`.

Pins: [`app/requirements.txt`](../requirements.txt), [`app/requirements-dev.txt`](../requirements-dev.txt), Docker `infra/docker/*/requirements.txt`. Runtime: [`engineering-python-313-runtime.md`](engineering-python-313-runtime.md). CloudOps: [`engineering-devops-cloudops-senior.md`](engineering-devops-cloudops-senior.md).

O ambiente do indicador declara `httpx==0.28.1` em `indicator/app/requirements.txt` para o modulo residual `real_market_feed` e seus testes; o treino institucional usa apenas OHLC publico da Deriv.

Consulte `aether-architecture-senior.mdc` e as skills globais `python-pro` e `verification-before-completion`.

## Stack host (pins)

| Lib | Versao | Papel |
|-----|--------|--------|
| websockets | 17.4 | WSS Deriv |
| httpx | 0.28.1 | HTTP async (meta/loss) |
| python-dotenv | 1.2.4 | `.env` bootstrap |
| numpy | 2.5.4 | arrays / ML |
| polars | 2.1.0 | DataFrame SSOT |
| rich | 15.0.0 | terminal |
| redis[hiredis] | >=5.0 | estado + settlement |
| asyncpg | >=0.30 | Timescale |
| minio | >=7.2 | artefatos S3 |
| torch | 2.15.0 / 2.15.0+cu132 | Laya CUDA host / CI |
| laya | 0.5.5 | Motor continuo System 1 (`convaiinnovations/laya`) |
| opentelemetry-api / sdk / exporter-otlp | 1.46.1 | Traces distribuídos OTLP HTTP -> Tempo |
| opentelemetry-instrumentation-* | 0.67b1 | Auto-instrumentação httpx, asyncpg, redis e logging |

Dev: ruff 0.17.6, pre-commit 4.7.0, interrogate 1.7.0, vulture 2.16, bandit 1.9.4, pip-audit 2.10.1, pytest 9.2.0 + asyncio/mock/timeout/xdist/cov, hypothesis 6.170.17.

---

## 1. Rede e streaming

### websockets 17.4

- Internals: sans-I/O + `websockets.speedups` (C/Cython); frames RFC 6455 desacoplados do transporte asyncio.
- **SSOT connect:** `max_size=4_194_304` (4 MiB), `ping_interval=20`, `ping_timeout=10` (WSL/NAT half-open). Defaults em `websocket_connect.apply_websocket_connect_defaults`.
- Heartbeat de app (`{"ping": 1}`) permanece; ping da lib cobre sockets mortos.
- **Armadilhas:** `PayloadTooBigError` se payload > `max_size`; `async for` sem consumo gera backpressure TCP; nao omitir `max_size`/`ping_*` em connects novos.

### httpx 0.28.1

- Pools HTTP/1.1 via httpcore; **singleton** por loop (`build_persistent_http_client` com `Limits`).
- **Proibido:** `AsyncClient()` por request / por sinal (renegocia TLS e esgota FDs).
- Timeouts padrao httpx sao estritos (~5s).
- Preferir caminhos assincronos unificados.

### python-dotenv 1.2.4

- So no bootstrap; `load_dotenv()` default `override=False` (env do SO/Compose ganha).
- Tudo e `str` — parse/validacao em infra, nao no hot path de ticks.

---

## 2. Vetorizacao

### numpy 2.5.4

- ABI 2.x / DType API; wheels C devem ser binarios compatíveis.
- Preferir views (slice, `ravel`) a `.flatten()` / copias.
- Type promotion 2.x e mais estrita (evitar promover tudo a float64 por acidente).

### polars 2.1.0 (SSOT DataFrame)

- Arrow columnar; **pandas proibido** (`to_pandas`, dual-stack, 3a lib DF).
- Preferir `LazyFrame` (predicate/projection pushdown); codigo novo nao deve encadear eager materializando a cada passo.
- Polars libera o GIL (Rayon): queries pesadas → `asyncio.to_thread` / executor.
- Host: `POLARS_MAX_THREADS=2` via `setdefault` no bootstrap (`app/run.py`) para nao saturar o loop.

---

## 3. Estado, persistencia, artefatos

### redis[hiredis]

- `redis.asyncio` + parser C RESP; pipelines para RTT baixo.
- Settlement SSOT: ZSET `settlement:queue:priority` (nunca Streams sem mandato).
- `decode_responses=True` ok para estado texto; payloads binarios de baixa latencia preferem bytes.
- Pool: nao esgotar `max_connections` sob fan-out de tasks.

### asyncpg

- Prepared LRU por conexao; `copy_records_to_table` / batch para ticks.
- Direto ao Timescale (sem PgBouncer transaction mode).
- `CancelledError` descarta conexao contaminada — monitorar churn do pool; evitar `idle in transaction`.

### minio

- SDK sync/urllib3: **sempre** `await asyncio.to_thread(...)` ([`minio_model_store.py`](../src/infrastructure/storage/minio_model_store.py)).
- Validar integridade (ETag/hash) antes de `joblib`/torch load.

---

## 4. ML

### torch 2.6.0

- Inferencia: `torch.inference_mode()`; hot path `to_thread(_predict_sync)` via `laya==0.5.5`.
- Warm-up CUDA no startup (`LayaDecisionAdapter.warmup()`).
- `torch.compile` = opt-in offline; nao obrigar no DEMO live.

### opentelemetry 1.46.1

- Auto-instrumentacao configurada em `otel_auto.py` (`HTTPX`, `AsyncPG`, `Redis`, `Logging`) com exportacao OTLP HTTP para o Grafana Tempo.

---

## 5. Dev / QA

| Ferramenta | Papel |
|------------|--------|
| ruff | lint+format (E,F,B,I,UP,ASYNC) |
| pre-commit | gates isolados |
| interrogate / vulture | docstrings / morto (Protocols: cuidado falso positivo) |
| bandit / pip-audit | SAST / CVE |
| pytest-asyncio | `asyncio_mode`; escopo de loop alinhado a fixtures session |
| pytest-xdist | isolar Redis/TS por worker |
| pytest-timeout | hangs asyncio |
| pytest-cov | **CI / validacao**; nao no TDD local iterativo |
| hypothesis | Property-based so em invariantes Kelly / `p_eff` FLIP; nao no runtime |

Nao pinar `coverage` se `pytest-cov` ja esta no requirements-dev.

---

## Principios de governanca

1. Declarar todo `import` first-party no requirements do ambiente certo.
2. Nao pinar so-transitivo de wrapper.
3. Uma lib por papel; DataFrame = **somente Polars**.
4. Apos bump numpy/torch/sklearn: `pip check` + smoke import no WSL.

| Camada | Libs | Padrao sênior |
|--------|------|----------------|
| Network | websockets, httpx | reuse; `max_size`/ping; sem client por request |
| Vetores | numpy, polars | zero-copy/views; Lazy; offload do loop |
| Estado | redis, asyncpg, minio | pipelines; COPY/batch; MinIO em thread |
| ML / Inferencia | torch, laya | inference_mode; warmup no startup; offload em thread |
| Observabilidade | opentelemetry-* | BatchSpanProcessor OTLP HTTP; unificacao de trace_id |
| QA | ruff, pytest-*, hypothesis | loop scope; xdist isolado; cov 100% no CI; Hypothesis so dominio |

## Anti-padroes

- `AsyncClient()` no hot path; omitir `max_size`/`ping_*` no WSS
- Polars eager em cadeia + query pesada no thread do loop
- MinIO sync na corrotina; inferencia CUDA bloqueando o event loop asyncio
- pandas / `to_pandas`; Streams no settlement

## Onde editar

| Ambiente | Arquivo |
|----------|---------|
| Runtime / treino host | `app/requirements.txt` |
| Pre-commit / testes | `app/requirements-dev.txt` |
| Containers meta / loss | `infra/docker/*/requirements.txt` |

O Makefile encaminha `AETHER_NEW_SESSION` pelo WSLENV ao Python do motor. O módulo de aplicação `account_session.py` coordena a troca e o adaptador Redis mantém o histórico por conta. A saída do Python e do Mutmut usa UTF-8 também no Conda do Windows.
