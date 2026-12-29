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

Motor quantitativo assincrono de baixa latencia em **CPython 3.13 + PyTorch CUDA** para execucao continua de contratos **Rise/Fall de 1 minuto (`CALL`/`PUT`)** no ativo sintetico **`R_10`** (Deriv), com **100% da decisao direcional** delegada ao modelo base **Laya System 1** (`convaiinnovations/laya`, `vegaml=False`), inferência simétrica com verificação dos tokens de cada critério e do estado, dimensionamento **`kelly_selective`**, protecao pre-compra contra derrapagem adversa em ATR e observabilidade distribuida completa.

---

## Visao Geral da Arquitetura (DDD + Hexagonal)

O sistema e estruturado sob **Domain-Driven Design (DDD)** e **Arquitetura Hexagonal (Ports & Adapters)**, com isolamento estrito validado por testes arquiteturais em [`test_ddd_gates.py`](tests/unit/architecture/test_ddd_gates.py):

| Camada | Diretorio | Responsabilidade e Invariantes |
| --- | --- | --- |
| **Domain** | `src/domain/` | Nucleo puro sem imports de infraestrutura, `laya`, `torch`, `redis` ou `asyncpg`. Contem indicadores causais (`compute_indicators`), `kelly_recovery.py`, `laya_skip_policy.py`, `decision/linear_gates.py`, `decision/linear_logl2_policy.py` e modelos imutaveis. |
| **Application** | `src/application/` | Portas `Protocol` em [`outbound.py`](src/application/ports/outbound.py) e [`linear_broker.py`](src/application/ports/linear_broker.py), orquestracao do ciclo M1 (`orchestrator/`) e execucao D1 (`linear_runner.py`). |
| **Infrastructure** | `src/infrastructure/` | Adaptadores Deriv WebSocket/REST (`api/`, `handlers/`), brokers lineares (`brokers/`: `MT5LinearBrokerAdapter`, `PaperLinearBrokerAdapter`), inferencia GPU Laya (`inference/`), buffer nativo em Rust (`native/`), estado/fila Redis ZSET (`state/`), persistencia TimescaleDB/MinIO (`market/`, `storage/`) e telemetria OpenTelemetry/Prometheus (`telemetry/`). |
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
    WS["Deriv WSS / REST (canal duplo market + broker)"] --> SH["StreamHandler M1 (250 barras fechadas, g=60s)"]
    SH --> IND["compute_indicators (EMA, Wilder RSI, MACD, Stoch, ADX/DI, ATR, BB, KC, Hurst, Z)"]
    IND --> NAR["laya_narrative (contexto causal em 3 estados)"]
    NAR --> CTX["LayaContext (tokenizer real, dropped=0)"]
    CTX --> LAYA["LayaDecisionAdapter (passadas simetricas CALL/PUT + PUT/CALL)"]
    LAYA --> SKIP{"laya.skip_policy (filtros estruturais e teto de score)"}
    SKIP -- "SKIP" --> LOG["Log SKIP | ... (sem chamar proposal)"]
    SKIP -- "EXECUTAR" --> GATE{"Gate virtual e autorização demo"}
    GATE -- "VETO" --> LOG
    GATE -- "OK" --> QUOTE["Cotação preliminar e revalidação da proposta final"]
    QUOTE --> SLIP{"SPOT_SLIP_VETO (<= 0.15 ATR)"}
    SLIP -- "DERRAPAGEM ADVERSA" --> VETO["SKIP | spot_slippage (recota uma vez em demo M1)"]
    SLIP -- "OK" --> INTENT["PurchaseIntent + Buy WSS 1m"]
    INTENT --> SETTLE["Redis ZSET + TimescaleDB -> Reconciliacao ativa"]
    SETTLE --> SW{"realized_session_pnl >= stop_win_pct"}
    SW -- "SIM" --> STOP["STOP_WIN gracioso (exit 0)"]
    SW -- "NAO" --> SH
```

### Garantias de Execucao e Resiliencia

1. **Inferencia Simetrica e Sem Truncamento:** o `LayaDecisionAdapter` executa duas passadas (`CALL/PUT` e `PUT/CALL`) via `average_symmetric_probs`, eliminando vies posicional, enquanto `encode_laya_context` e `validate_laya_usage` rejeitam qualquer truncamento de tokens (`dropped > 0`).
2. **Proteção econômica.** O SSOT seleciona `demo_probe` em conta demo USD verificada via WSS. Sem manifesto, `demo-live` usa duas perdas virtuais consecutivas, corte de 51% e Recovery `loss_plus_win`. O estudo formal exige manifesto M1 e stake de US$ 1. A confirmação em `kelly` também exige EV positivo na proposta final.
3. **Guarda Pre-Compra contra Derrapagem (`SPOT_SLIP_VETO`):** `validate_adverse_spot_slippage` compara o `spot` em tempo real da proposta contra o `close` da vela fechada em unidades de `ATR`, com limite de `0.15 ATR`. No perfil `demo-live` M1, `orchestrator.execution.retry_slippage_once` permite uma nova cotação no tick seguinte apenas se o score superar o equilíbrio do payout. O adaptador revalida a conta, o prazo de 15 s, o saldo, o payout, a stake e a derrapagem de 0,15 ATR antes de reservar a intenção. Um tick repetido ou ainda adverso cancela a entrada. A recotação não reenvia compras.
4. **Reconciliacao Ativa e Estado:** `PurchaseIntent` protege o ciclo contra quedas de WebSocket entre `proposal` e `buy`, reconciliando contratos pendentes diretamente contra `portfolio` e `profit_table` da Deriv, com fila de liquidacao em **Redis ZSET** e auditoria historica em **TimescaleDB**.
5. **Stop-Win Realizado:** `stop_win_pct` (`2.00%`) e avaliado exclusivamente sobre `realized_session_pnl`, imune a movimentacoes externas de saldo.

---

## Configuracao SSOT (`config/settings.json`)

| Secao | Parametro | Valor Atual | Funcao |
| --- | --- | --- | --- |
| `anchor` / `symbols` | `R_10` | `["R_10"]` | Ativo sintetico unico em velas M1 (`60s`) |
| `laya` | `model_id` | `convaiinnovations/laya` | Modelo base `vegaml=False` com inferencia GPU CUDA |
| `laya.skip_policy` | `enabled` | `false` | Filtros técnicos opcionais |
| `laya.virtual_loss` | `threshold` / `demo_min_probability` | `2` / `0.51` | Perdas virtuais consecutivas e escore mínimo para o demo operacional |
| `laya` | `entry_window_seconds` | `15` | Janela maxima apos fechamento da vela M1 |
| `orchestrator.execution` | `max_adverse_spot_slippage_atr` | `0.15` | Limite maximo de derrapagem adversa na proposta |
| `risk_management.kelly` | `mode` / `floor_enabled` | `kelly_selective` / `false` | Dimensionamento seletivo e gate calibrado na confirmação |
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
| `make docker-up` / `make docker-reset` | Sobe a stack de infraestrutura ou recria volumes limpos |
| `make app-binary` / `make app-binary-paper` | Inicia Opcoes Binarias D1 em Bolsas Reais via Deriv WSS (`Paroli 2,5%->5%`, `3d`) ou testa 1 ciclo em `paper` |
| `make app-forex` / `make app-forex-paper` | Inicia motor Forex D1 no Deriv MT5 (`\|Z\|>2.0`, `TP 2.0 / SL 1.0 ATR`, `Paroli 2,5%->5%`) ou testa 1 ciclo em `paper` |
| `make app-forex-train` / `make app-forex-recon` | Atualiza artefatos LogL2 Forex e executa benchmark nos pares do Deriv MT5 |
| `make app-cuda-install` / `make app-cuda-check` | Instala PyTorch com CUDA 13.2 e valida inferencia real do Laya na GPU |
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
- **Orquestrador & Ciclo M1:** [`docs/engineering-orchestrator.md`](docs/engineering-orchestrator.md)
- **Configuracoes SSOT:** [`docs/engineering-settings-ssot.md`](docs/engineering-settings-ssot.md)
- **Historico de Versoes:** [`docs/CHANGELOG.md`](docs/CHANGELOG.md)

A comparação offline das três rubricas em quatro semanas do histórico R_10 M5 usa o histórico público e contabiliza as cotações conciliadas. [Protocolo e reprodução](docs/validacao-rubrica-laya.md)

Para comparar Laya, Laya calibrado, regressão logística e Naive Bayes sem compras, configure `laya.execution_mode` como `"shadow"` em `config/settings.json` e execute `make app-run` (avaliado pelo `UnifiedShadowRuntime` e consolidado via `tools.generate_unified_shadow_report`). [Protocolo e limites da simulação](docs/validacao-rubrica-laya.md#comparador-m1-integrado)

A pergunta direcional do Laya compara o próximo fechamento M1 com o último fechamento já encerrado. O contexto separa tendência, variação entre fechamentos e extensão da faixa.

O estudo histórico de Keltner comparou a mesma proposta demo e a mesma sequência de ticks com e sem o veto. [Protocolo](docs/validacao-rubrica-laya.md#keltner-isolado-em-sombra)

O teto absoluto é 5% da banca, arredondado para baixo ao centavo. Os indicadores usam velas M1 e preservam as fórmulas e janelas em barras da configuração M5. O protocolo de triagem, coleta e confirmação está na [validação da rubrica](docs/validacao-rubrica-laya.md).

## Continuidade e retomada da conta demo

Em M1, o Recovery permanece ativo com teto de 1% do saldo por ordem de recuperação. Perdas acumuladas e queda desde o pico não interrompem compras. A base de 0,5%, o stop win de 2% e o gate 2/2 permanecem ativos.

Use `make app-run` para retomar a sessão existente, inclusive para conciliar pendências. Para abrir uma sessão nova, use uma única vez `AETHER_NEW_SESSION=demo-001 make app-run` no WSL. Escolha um identificador inédito a cada troca intencional. Reutilizar o mesmo valor mantém a sessão atual. O comando inicia o motor demo operacional e pode gerar compras após os gates.

A continuidade depende do volume Redis. Preserve esse volume e confira as [condições de retomada](docs/engineering-orchestrator.md#continuidade-por-conta) antes de atualizar uma instalação antiga.
