# AGENTS.md — Aether Quantum Engine (Branch Laya Continuo R_10)

Ponto de entrada unico e soberano para agentes autonomos de IA e desenvolvedores nesta branch de refatoracao 100% orientada ao **Laya System 1**.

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
- **Politica de Continuidade e SKIP Configuravel:** A direcao binaria (`CALL`/`PUT`) e 100% decidida pelo Laya (em empate exato `0.5 / 0.5`, `ema_20 >= ema_50 -> CALL`, senao `PUT`). Filtros de `SKIP` sao opcionais e configuraveis exclusivamente via `laya.skip_policy` em `config/settings.json` (`min_probability`, `min_body_atr`, `bb_extreme_margin`, `bb_extreme_requires_counter_candle`, `block_counter_momentum`, `block_strong_counter_trend`, `max_counter_streak`), registrando `SKIP | ...` no log. O encerramento gracioso da sessao ocorre quando o stop-win configuravel em `risk_management.params.stop_win_pct` (atualmente `0.05` = `5%`) e atingido.
- **Pacote de Indicadores Passado ao Laya (`compute_indicators`):** `EMA(9,20,21,50)`, `ema_spread_atr`, `ema20_slope`, `ema50_slope`, `RSI(7,14)`, `MACD(12,26,9)`, `Stochastic(14,3)`, `CCI(14)`, `CMO(14)`, `Williams%R(14)`, `ROC(14)`, `ADX/DI(14,20)`, `ATR(14,50)`, `atr_ratio`, `Bollinger %B/Width`, `Keltner %B`, `Hurst(14)`, `body_atr`, `upper/lower_wick_atr`, `candle_dir`, `streak` e `session_zscore`.
- **Logs Obrigatorios no `make app-run`:** Todo ciclo M5 imprime `INDICATORS | ...` (todos os indicadores calculados) e `LAYA_DECISION | ...` (`dir`, `P(CALL)`, `P(PUT)`, `prob`, `conf`, `lat`, `stake`, `banca`).
- **Integridade de Inferencia:** Usar exclusivamente o buffer M5 fechado, com pelo menos 51 barras e identidade preservada durante a inferencia. Dimensionar o contexto pelo tokenizer real e rejeitar truncamento; `LAYA_CONTEXT` registra epoch, assinatura e consumo de tokens. Nao alterar probabilidades artificialmente nem interpretar confianca como taxa de acerto financeiro validada.
- **Formatacao Numerica:** Exibir valores de indicadores, probabilidades, confianca, latencia, duracoes e dinheiro com duas casas decimais nos logs Python. Preservar precisao dos calculos, dados de inferencia, metricas Prometheus, identificadores, epochs e contagens tecnicas.

### Gestao de Capital e Dimensionamento (`kelly_selective`):
- **Kelly Fracionado:** `f=(b*p-(1-p))/b`, multiplicador e teto base configuraveis via `risk_management.kelly.fraction` (atual `0.05`) e `risk_management.kelly.max_base_pct` (atual `0.0125`) com payout liquido cotado. Nao elevar probabilidades para fabricar edge.
- **Modo Seletivo (`kelly_selective`):** Com `floor_enabled: false` e `skip_policy.min_probability: 0.562`, ciclos sem vantagem matematica positiva (`edge <= 0`) sao vetados (`SKIP`), preservando o teto absoluto de 5% por ordem quando houver edge positivo.
- **Protecao de Derrapagem:** `orchestrator.execution.max_adverse_spot_slippage_atr` (`0.10 ATR`) veta compras cujo `spot` na cotacao ja se deslocou contra a direcao acima do limite configurado.
- **Treinamento GPU:** Preparar 90 dias R_10 M5, dividir temporalmente 60/10/10/20 e calibrar fora do treino; treinamento exige CUDA. Promover e ativar por padrao o checkpoint selecionado em `laya.approved_checkpoint` (via `make app-promote` ou `--allow-unapproved-override` em Demo, preservando validacao de hashes e `approval.json`). Referencia: `docs/laya-training.md`.
- **Make e CUDA:** `make app-cuda-install` instala PyTorch CUDA; `app-cuda-check` e `app-cuda-train-check` validam inferencia e backward sem ordens. Usar `app-prepare`, `app-train`, `app-evaluate`, `app-promote` e `app-run`; perfil auto=head em GPUs de ate 12 GiB. Full exige 12 GiB livres, head exige 3 GiB livres. Runtime e treino verificam CUDA antes de iniciar pelo Makefile.
- **Organizacao do Make:** Ajuda compacta em App, CI/CD e Docker, somente comandos e descricoes objetivas em uma frase; CI/CD subdividido em Local, Pre-commit e Workflows. Sem metadados, caminhos ou tutoriais no menu. Rotina diaria: docker-up seguido de app-run; orientacoes completas em docs/laya-training.md.

---

## 4. Proibicoes Globais e Hard Gates

1. Ultrapassar o teto de **5% da banca** por ordem, fabricar edge para Kelly ou introduzir Martingale/D'Alembert geometrico.
2. Criar ou manter arquivos em `src/**/*.py` acima de **300 linhas**.
3. Reduzir a cobertura de testes unitarios em `src` abaixo de **100%**.
4. Utilizar pandas ou inserir emojis em codigo, logs, docs ou commits.

---

## 5. Harness de Agentes de IA (`.agents/`) e Documentacao (`docs/`)

- **Regras:** [`.agents/rules/`](.agents/rules/) (`aether-laya-decision.mdc`, `aether-engineering.mdc`, `aether-domain-pure.mdc`, `aether-testing.mdc`, etc.).
- **Habilidades:** [`.agents/skills/`](.agents/skills/) (`aether-laya-engine`, `aether-architecture-senior`, `aether-precommit`, etc.).
- **Documentacao Principal:** [docs/strategy-laya.md](docs/strategy-laya.md), [docs/arquitetura.md](docs/arquitetura.md), [docs/engineering-settings-ssot.md](docs/engineering-settings-ssot.md), [docs/engineering-orchestrator.md](docs/engineering-orchestrator.md).
