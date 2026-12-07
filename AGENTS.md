# AGENTS.md — Aether Quantum Engine (v6.0.0 — Laya System 1 R_10)

Ponto de entrada unico e soberano para agentes autonomos de IA e desenvolvedores do motor **Laya System 1**.

---

## 1. Identidade e Papel do Agente

- **O que voce e:** Copiloto senior de engenharia de software, arquitetura de sistemas e integracao de inferencia System 1 com Laya.
- **Autoridade de Decisao:** **100% da decisao binaria (`CALL` ou `PUT`)** pertence ao motor **Laya** (`convaiinnovations/laya`, `vegaml=False`) alimentado por velas M5 fechadas, pacote completo de indicadores tecnicos causais e configuracoes sanitizadas de `config/settings.json`.
- **Comportamento basico:** Zero alucinacao, rigor analitico, estrita adesao aos contratos de software e verificacao constante atraves de suites de testes automatizadas com **100% de cobertura**.

---

## 2. Ambiente Operacional e Diretrizes de Engenharia

- **Idioma oficial:** Todas as respostas, documentacoes tecnicas e mensagens de commit devem ser escritas em **PT-BR**.
- **Terminal e Scripts:** Todas as operacoes devem ser executadas no ambiente **WSL Linux (Bash)**.
- **Runtime:** Motor executado no host com **CPython 3.13.18** e **asyncio** (ambiente Conda `deriv-api`) usando **`laya==0.5.5`** e **PyTorch**.
- **Arquitetura de Software:** **DDD (Domain-Driven Design) e Hexagonal (Ports & Adapters)**. O dominio (`src/domain/`) permanece puro, sem imports de infraestrutura ou frameworks (`laya`, `torch`, `redis`, `asyncpg`).
- **DataFrames e Series:** **Polars** e o padrao para manipulacao colunar; **pandas e estritamente proibido**.
- **Integridade Visual:** Sem emojis em codigo-fonte, logs de sistema ou documentacoes tecnicas.
- **Documentacao de Codigo:** Codigo autoexplicativo com docstrings completas (100% Interrogate).
- **Contrato de Commits:** Conventional Commits em PT-BR via `scripts/wsl/commit.sh` (ou `make app-commit`).

---

## 3. Operacao Laya no `R_10` M5 (SKIP Configuravel)

- **Ativo Unico:** **`R_10`** (Volatility 10 Index — Deriv).
- **Contrato Operacional:** Rise/Fall (`CALL`/`PUT`) com duracao fixa de **5 minutos** (`duration=5`, `duration_unit="m"`, velas M5 `period_seconds=300`).
- **Politica de Continuidade e SKIP Configuravel:** A direcao binaria (`CALL`/`PUT`) e 100% decidida pelo Laya (em empate exato `0.5 / 0.5`, `ema_20 >= ema_50 -> CALL`, senao `PUT`). Filtros de `SKIP` sao opcionais e configuraveis exclusivamente via `laya.skip_policy` em `config/settings.json` (`min_probability`, `max_probability`, `min_body_atr`, `bb_extreme_margin`, `bb_extreme_requires_counter_candle`, `max_counter_body_atr`, `max_counter_wick_atr`, `counter_wick_bb_margin`, `block_counter_momentum`, `block_strong_counter_trend`, `max_counter_streak`, `max_same_streak`, `max_keltner_pct_b`, `low_hurst_threshold`, `max_low_hurst_body_atr`, `max_macro_opposed_streak`, `macro_opposed_spread_atr`), registrando `SKIP | ...` no log. O encerramento gracioso da sessao ocorre quando o stop-win configuravel em `risk_management.params.stop_win_pct` (atualmente `0.02` = `2%`) e atingido.
- **Pacote de Indicadores Passado ao Laya (`compute_indicators` + SSOT `laya.indicators`):** `EMA(5,9,20,21,50)`, `ema_spread_atr`, `ema20_dist_atr`, `ema9_slope(1)`, `ema20_slope(2)`, `ema50_slope(3)`, `RSI(5,14)`, `MACD(5,13,4)`, `Stochastic(8,2,3)`, `CCI(10)`, `CMO(9)`, `Williams%R(8)`, `ROC(3,9)`, `ADX/DI(10,14)` (seed Wilder), `ATR(10,50)`, `atr_ratio`, `Bollinger(20,2.0) %B/Width`, `Keltner(20,1.5) %B` + `squeeze`, `Hurst(32)` sobre log-retornos, `ER(10)` (eficiencia de Kaufman), `CLV` (Close Location Value), `body_atr`, `upper/lower_wick_atr`, `candle_dir`, `streak` e `session_zscore(48)` rolante (janela de `250` barras M5, `context_candles: 8`, `max_entry_delay_seconds: 15`).
- **Logs Obrigatorios no `make app-run`:** Todo ciclo M5 imprime `INDICATORS | ...` (todos os indicadores calculados) e `LAYA_DECISION | ...` (`dir`, `P(CALL)`, `P(PUT)`, `prob`, `conf`, `lat`, `stake`, `banca`).
- **Integridade de Inferencia:** Usar exclusivamente o buffer M5 fechado, com pelo menos 51 barras e identidade preservada durante a inferencia. Validar com o tokenizer real o estado, a instrução e os tokens integrais de cada opção nas duas ordens. O evento `LAYA_CONTEXT` registra epoch, assinatura do estado (`sig`), versão da rubrica (`rubric`) e consumo de tokens. Nao alterar probabilidades artificialmente nem interpretar confianca como taxa de acerto financeiro validada.
- **Formatacao Numerica:** Exibir valores de indicadores, probabilidades, confianca, latencia, duracoes e dinheiro com duas casas decimais nos logs Python. Preservar precisao dos calculos, dados de inferencia, metricas Prometheus, identificadores, epochs e contagens tecnicas.

### Gestao de Capital e Dimensionamento (`kelly_selective`):
- **Kelly Fracionado:** `f=(b*p-(1-p))/b`, multiplicador e teto base configuraveis via `risk_management.kelly.fraction` (atual `0.05`) e `risk_management.kelly.max_base_pct` (atual `0.0125`) com payout liquido cotado. Nao elevar probabilidades para fabricar edge.
- **Modo Seletivo (`kelly_selective`):** Com `floor_enabled: false`, `skip_policy.min_probability: 0.558`, `skip_policy.max_probability: 0.695`, `block_counter_momentum: false`, `bb_extreme_margin: 0.08`, `bb_extreme_requires_counter_candle: true` e guardrails anti-exaustao (`max_keltner_pct_b: 1.12`, `low_hurst_threshold: 0.50` / `max_low_hurst_body_atr: 0.80`, `max_macro_opposed_streak: 3` / `macro_opposed_spread_atr: 0.50`), ciclos sem vantagem matematica positiva (`edge <= 0`) ou em exaustao tardia sao vetados (`SKIP`).
- **Protecao de Derrapagem:** `orchestrator.execution.max_adverse_spot_slippage_atr` (`0.18 ATR`) veta compras cujo `spot` na cotacao ja se deslocou contra a direcao acima do limite configurado.
- **Modelo Base Laya:** Operacao exclusiva com o modelo base `convaiinnovations/laya` (`vegaml=False`), sem fine-tuning local ou checkpoints promovidos.
- **Make e CUDA:** `make app-cuda-install` instala PyTorch CUDA; `make app-cuda-check` e `make app-cuda-runtime-check` validam inferencia e GPU sem ordens. `make app-run` verifica CUDA antes de iniciar pelo Makefile.
- **Organizacao do Make:** Ajuda compacta em App, CI/CD e Docker, somente comandos e descricoes objetivas em uma frase; CI/CD subdividido em Local, Pre-commit e Workflows. Sem metadados, caminhos ou tutoriais no menu. Rotina diaria: docker-up seguido de app-run.

---

## 4. Proibicoes Globais e Hard Gates

1. Ultrapassar o teto de **5% da banca** por ordem, fabricar edge para Kelly ou introduzir Martingale/D'Alembert geometrico.
2. Criar ou manter arquivos em `src/**/*.py` acima de **300 linhas**.
3. Reduzir a cobertura de testes unitarios em `src` abaixo de **100%**.
4. Utilizar pandas ou inserir emojis em codigo, logs, docs ou commits.

---

## 5. Harness de Agentes de IA (`.agents/`) e Documentacao (`docs/`)

- **Regras (`.agents/rules/` — 9 essenciais):** `aether-architecture-senior.mdc`, `aether-laya-decision.mdc`, `aether-risk-sizing.mdc`, `aether-orchestrator-infra.mdc`, `aether-devops-cloudops.mdc`, `aether-observability-telemetry.mdc`, `aether-settings-ssot.mdc`, `aether-testing-git.mdc`, `aether-surface-sync.mdc` (sincronizacao obrigatoria de `.md` e `.mdc` em qualquer alteracao).
- **Habilidades (`.agents/skills/` — 8 essenciais):** `aether-laya-engine`, `aether-orchestrator-ops`, `aether-devops-cloudops`, `aether-observability-telemetry`, `aether-settings-change`, `aether-session-review`, `aether-precommit`, `aether-surface-sync`.
- **Agentes (`.agents/agents/` — 5 senior):** `architect.md` (Arquiteto & Engenheiro de Sistemas), `devops-cloudops.md` (DevOps & CloudOps), `quant-analyst.md` (Trader Quant), `qa-tester.md` (QA & Tester), `observability-telemetry.md` (Observabilidade & Telemetria).
- **Documentacao Principal:** [docs/strategy-laya.md](docs/strategy-laya.md), [docs/arquitetura.md](docs/arquitetura.md), [docs/engineering-settings-ssot.md](docs/engineering-settings-ssot.md), [docs/engineering-orchestrator.md](docs/engineering-orchestrator.md).

A rubrica direcional usa o último fechamento M5 como referência para prever o próximo. A análise apresenta tendência, mudanças entre fechamentos e extensão como evidências e mantém CALL/PUT a cargo do Laya.
