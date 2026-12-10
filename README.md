# Aether Quantum Engine

[![Release v6.0.0](https://img.shields.io/badge/release-v6.0.0-blue?style=for-the-badge)](https://github.com/victorh-silveira/aether-quantum-engine/releases)
[![CI/CD](https://img.shields.io/badge/ci%2Fcd-passing-brightgreen?style=for-the-badge)](https://github.com/victorh-silveira/aether-quantum-engine/actions)
[![Python 3.13](https://img.shields.io/badge/python-3.13.18-blue?style=for-the-badge)](https://www.python.org/)
[![Laya System 1](https://img.shields.io/badge/laya-0.5.5_base-purple?style=for-the-badge)](https://huggingface.co/convaiinnovations/laya)
[![PyTorch CUDA](https://img.shields.io/badge/pytorch-cuda_13.2-orange?style=for-the-badge)](https://pytorch.org/)
[![Polars Zero-Copy](https://img.shields.io/badge/polars-zero--copy-teal?style=for-the-badge)](https://pola.rs/)
[![Rust Native Core](https://img.shields.io/badge/rust-aether__core__rs-black?style=for-the-badge)](native/aether_core/)
[![Architecture DDD](https://img.shields.io/badge/architecture-ddd_%2B_hexagonal-slate?style=for-the-badge)](docs/arquitetura.md)
[![Coverage 100%](https://img.shields.io/badge/coverage-100.00%25-brightgreen?style=for-the-badge)](docs/engineering-standards.md)

Motor quantitativo assincrono de baixa latencia em **CPython 3.13 + PyTorch CUDA** para execucao continua de contratos **Rise/Fall de 5 minutos (`CALL`/`PUT`)** no ativo sintetico **`R_10`** (Deriv), com **100% da decisao direcional** delegada ao modelo base **Laya System 1** (`convaiinnovations/laya`, `vegaml=False`), inferência simétrica com verificação dos tokens de cada critério e do estado, dimensionamento **`kelly_selective`**, protecao pre-compra contra derrapagem adversa em ATR e observabilidade distribuida completa.

---

## Visao Geral da Arquitetura (DDD + Hexagonal)

O sistema e estruturado sob **Domain-Driven Design (DDD)** e **Arquitetura Hexagonal (Ports & Adapters)**, com isolamento estrito validado por testes arquiteturais em [`test_ddd_gates.py`](tests/unit/architecture/test_ddd_gates.py):

| Camada | Diretorio | Responsabilidade e Invariantes |
| --- | --- | --- |
| **Domain** | `src/domain/` | Nucleo puro sem imports de infraestrutura, `laya`, `torch`, `redis` ou `asyncpg`. Contem indicadores causais (`compute_indicators`), `kelly_recovery.py`, `laya_skip_policy.py` e modelos imutaveis. |
| **Application** | `src/application/` | Portas `Protocol` em [`outbound.py`](src/application/ports/outbound.py) (`LayaDecisionPort`, `MarketCandlePort`, `SettlementQueuePort`) e orquestracao do ciclo M5 (`orchestrator/`), reconciliacao ativa de intencoes e sessao. |
| **Infrastructure** | `src/infrastructure/` | Adaptadores Deriv WebSocket/REST (`api/`, `handlers/`), inferencia GPU Laya (`inference/`), buffer nativo em Rust (`native/`), estado/fila Redis ZSET (`state/`), persistencia TimescaleDB/MinIO (`market/`, `storage/`) e telemetria OpenTelemetry/Prometheus (`telemetry/`). |
| **Presentation** | `src/presentation/` | Logging estruturado em terminal e arquivo com contexto por ciclo (`[cN\|SYM\|t=...]`) e formatacao padronizada em duas casas decimais. |

### Hard Gates de Engenharia

- **Cobertura Unitaria:** **100.00%** obrigatoria em `src/` (`--cov-fail-under=100`).
- **Modularidade:** teto maximo de **300 linhas** por arquivo em `src/**/*.py`.
- **Manipulacao Colunar:** **Polars / Arrow zero-copy**; `pandas` e estritamente proibido.
- **Qualidade Estatica:** **Ruff**, **Interrogate** (`100%` de docstrings), **Vulture** (zero codigo morto), **Gitleaks**, **Hadolint**, **Trivy**, **Shellcheck** e **Rust Clippy (`-D warnings`)**.
- **Integridade Visual:** zero emojis em codigo-fonte, logs, commits e documentacao tecnica.

---

## Pipeline de Inferencia, Decisao e Execucao

```mermaid
flowchart LR
    WS["Deriv WSS / REST (canal duplo market + broker)"] --> SH["StreamHandler M5 (120 barras fechadas, g=300s)"]
    SH --> IND["compute_indicators (EMA, Wilder RSI, MACD, Stoch, ADX/DI, ATR, BB, KC, Hurst 50, Z)"]
    IND --> NAR["laya_narrative (contexto causal em 3 estados)"]
    NAR --> CTX["LayaContext (tokenizer real, dropped=0)"]
    CTX --> LAYA["LayaDecisionAdapter (passadas simetricas CALL/PUT + PUT/CALL)"]
    LAYA --> SKIP{"laya.skip_policy (filtros estruturais e teto de score)"}
    SKIP -- "SKIP" --> LOG["Log SKIP | ... (sem chamar proposal)"]
    SKIP -- "EXECUTAR" --> QUOTE["quote_laya_sizing + resize_laya_proposal"]
    QUOTE --> SLIP{"SPOT_SLIP_VETO (<= 0.18 ATR)"}
    SLIP -- "DERRAPAGEM ADVERSA" --> VETO["SKIP | spot_slippage (aborta compra)"]
    SLIP -- "OK" --> INTENT["PurchaseIntent + Buy WSS 5m alinhado ao fechamento"]
    INTENT --> SETTLE["Redis ZSET + TimescaleDB -> Reconciliacao ativa"]
    SETTLE --> SW{"realized_session_pnl >= stop_win_pct"}
    SW -- "SIM" --> STOP["STOP_WIN gracioso (exit 0)"]
    SW -- "NAO" --> SH
```

### Garantias de Execucao e Resiliencia

1. **Inferencia Simetrica e Sem Truncamento:** o `LayaDecisionAdapter` executa duas passadas (`CALL/PUT` e `PUT/CALL`) via `average_symmetric_probs`, eliminando vies posicional, enquanto `encode_laya_context` e `validate_laya_usage` rejeitam qualquer truncamento de tokens (`dropped > 0`).
2. **Dimensionamento `kelly_selective`:** calcula a fracao Kelly liquida sobre o payout real cotado na Deriv (`f = (b * p - (1 - p)) / b`, `fraction = 0.15`, `max_base_pct = 2.00%`, teto absoluto `5.00%`). Com `floor_enabled: false`, `min_edge: -0.08`, corte dinamico por regime (`min_probability: 0.54`, `trend_min_probability: 0.53` em tendencia com `ER10 >= 0.30`), `min_efficiency_ratio: 0.22`, guardrails anti-exaustao (`max_abs_zscore: 2.5`, `bb_extreme_margin: 0.08`, `max_keltner_pct_b: 1.08`, `max_same_streak: 3`) e `skip_policy.enabled: true`, ciclos com ruido, exaustao extrema, regime lateral ou contra-tendencia forte sao vetados.
3. **Guarda Pre-Compra contra Derrapagem (`SPOT_SLIP_VETO`):** `validate_adverse_spot_slippage` compara o `spot` em tempo real da proposta contra o `close` da vela fechada em unidades de `ATR(14)`, com limite de `0.18 ATR`.
4. **Reconciliacao Ativa e Estado:** `PurchaseIntent` protege o ciclo contra quedas de WebSocket entre `proposal` e `buy`, reconciliando contratos pendentes diretamente contra `portfolio` e `profit_table` da Deriv, com fila de liquidacao em **Redis ZSET** e auditoria historica em **TimescaleDB**.
5. **Stop-Win Realizado:** `stop_win_pct` (`2.00%`) e avaliado exclusivamente sobre `realized_session_pnl`, imune a movimentacoes externas de saldo.

---

## Configuracao SSOT (`config/settings.json`)

| Secao | Parametro | Valor Atual | Funcao |
| --- | --- | --- | --- |
| `anchor` / `symbols` | `R_10` | `["R_10"]` | Ativo sintetico unico em velas M5 (`300s`) |
| `laya` | `model_id` | `convaiinnovations/laya` | Modelo base `vegaml=False` com inferencia GPU CUDA |
| `laya.skip_policy` | `min_probability` / `trend_min_probability` | `0.54` / `0.53` | Corte dinamico por regime com guardrails anti-exaustao (`|Z|<=2.5`, `BB%B`, `KC%B`) |
| `laya.skip_policy` | `max_entry_delay_seconds` | `15` | Janela maxima apos fechamento da vela M5 |
| `orchestrator.execution` | `max_adverse_spot_slippage_atr` | `0.18` | Limite maximo de derrapagem adversa na proposta |
| `risk_management.kelly` | `mode` / `floor_enabled` | `kelly_selective` / `false` | Opera somente com edge positivo |
| `risk_management.kelly` | `fraction` / `max_base_pct` | `0.05` / `0.0125` | Fracao Kelly e teto base de `1.25%` por entrada |
| `risk_management.params` | `stop_win_pct` | `0.02` | Encerramento gracioso aos `+2.00%` realizados |

---

## Stack Tecnologica e Observabilidade

- **Runtime & Inferencia:** CPython `3.13.18` (Conda `deriv-api`), `asyncio`, `laya==0.5.5`, PyTorch CUDA `13.2`, Polars zero-copy e modulo nativo Rust (`native/aether_core/`, PyO3 + maturin).
- **Infraestrutura Docker (`infra/docker/`):** Redis (`hiredis` + AOF), TimescaleDB (`asyncpg` + hypertables), MinIO, Prometheus (`:9100/metrics`), Grafana (`:3000`) e Tempo (traces OTLP por `trace_id` de ciclo).

---

## Comandos Principais (`Makefile` via WSL)

### Operacao e GPU

| Comando | Descricao |
| --- | --- |
| `make docker-up` | Sobe a stack de infraestrutura (`TimescaleDB`, `Redis`, `MinIO`, `Prometheus`, `Grafana`, `Tempo`) |
| `make app-cuda-install` | Instala PyTorch com CUDA 13.2 e valida o runtime na GPU |
| `make app-cuda-check` | Executa inferencia real do modelo base `convaiinnovations/laya` na GPU sem enviar ordens |
| `make app-run` | Valida CUDA e inicia o motor continuo no `R_10` M5 com logs estruturados |
| `make docker-ps` / `make docker-logs` | Inspeciona estado e logs dos servicos da stack |

### Qualidade, Testes & CI/CD

| Comando | Descricao |
| --- | --- |
| `make app-lint` | Executa Ruff, Interrogate, Vulture, checagem JSON/YAML/Shell/Docker e Rust Clippy |
| `make app-validate` | Valida schemas JSON/YAML, scripts shell e compilacao Rust (`cargo check`) |
| `make app-test` | Executa toda a suite `pytest` com **100% de cobertura obrigatoria** + `cargo test` |
| `make app-security` | Audita dependencias, segredos (Gitleaks) e vulnerabilidades |
| `make app-pre-commit-run` | Roda todos os hooks de qualidade e seguranca do repositorio |
| `make app-commit` | Cria commit no padrao Conventional Commits em PT-BR via `scripts/wsl/commit.sh` |

---

## Documentacao Tecnica

- **Indice Central:** [`docs/README.md`](docs/README.md)
- **Guia de Agentes & Hard Gates:** [`AGENTS.md`](AGENTS.md)
- **Arquitetura DDD & Hexagonal:** [`docs/arquitetura.md`](docs/arquitetura.md)
- **Estrategia Laya System 1:** [`docs/strategy-laya.md`](docs/strategy-laya.md)
- **Orquestrador & Ciclo M5:** [`docs/engineering-orchestrator.md`](docs/engineering-orchestrator.md)
- **Configuracoes SSOT:** [`docs/engineering-settings-ssot.md`](docs/engineering-settings-ssot.md)
- **Historico de Versoes:** [`docs/CHANGELOG.md`](docs/CHANGELOG.md)

A comparação offline das três rubricas em quatro semanas de R_10 M5 usa o histórico público e contabiliza as cotações conciliadas. [Protocolo e reprodução](docs/validacao-rubrica-laya.md)

A coleta prospectiva em sombra consulta propostas demo e mede também os sinais pulados. [Protocolo e execução](docs/validacao-rubrica-laya.md#validação-prospectiva-em-sombra)

A pergunta direcional do Laya compara o próximo fechamento M5 com o último fechamento já encerrado. O contexto separa tendência, variação entre fechamentos e extensão da faixa.

O modo `tools.laya_shadow --keltner` compara a mesma proposta demo e o mesmo resultado por ticks com e sem o veto isolado. [Protocolo](docs/validacao-rubrica-laya.md#keltner-isolado-em-sombra)

No Kelly seletivo com edge positivo, `risk_management.kelly.base_pct: 0.005` determina a primeira ordem da sessão sobre o saldo disponível, arredondado para cima ao centavo. Após a primeira liquidação, a stake é o maior valor entre essa base e o Kelly fracionado, limitada pelo teto de 1,25% da banca e pelo teto absoluto de 5%.
