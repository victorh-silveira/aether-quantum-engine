# AGENTS.md — Aether Quantum Engine (v6.0.0 — Laya System 1 | R_10)

Contrato operacional soberano para agentes autonomos de IA e engenheiros do motor **Laya System 1**. Toda decisao de arquitetura, codigo, configuracao e operacao deve obedecer estritamente a este documento.

---

## Perfis e fluxo de trabalho

O ambiente Python deste projeto usa **CPython 3.13.18**, fixado em [`.python-version`](.python-version).

Separe decisão Laya, política de risco e execução. Preserve a configuração em config/settings.json e os adaptadores assíncronos. Valide decisão e reconciliação com eventos de sessão gravados e sem ordens reais.

- [CI/CD-Senior](.agents/agents/ci-cd-senior.md) — Execute `make ci-local` antes da entrega. As áreas obrigatórias são `ci-commitlint`, `ci-python`, `ci-docker`, `ci-shell`, `ci-rust`, `ci-workflows`.
- [DevOps-Senior](.agents/agents/devops-senior.md) — Coordena mudanças que cruzam build, CI e operação.
- [QA-Senior](.agents/agents/qa-senior.md) — Avalia critérios de aceite, riscos e prontidão da entrega.
- [Testes-Senior](.agents/agents/testes-senior.md) — Desenha e implementa testes de regressão por camada.
- [Observabilidade-Senior](.agents/agents/observabilidade-senior.md) — Avalia saúde, latência e falhas operacionais.
- [Logging-Senior](.agents/agents/logging-senior.md) — Revisa eventos de diagnóstico, correlação e redação de dados sensíveis.
- [Engenheiro de Software-Senior](.agents/agents/engenheiro-de-software-senior.md) — Implementa mudanças de comportamento preservando os contratos públicos.
- [Arquiteto de Software-Senior](.agents/agents/arquiteto-de-software-senior.md) — Revisa limites de domínio, portas e direção das dependências.
- [Python-Senior](.agents/agents/python-senior.md) — Revisa tipagem, recursos e compatibilidade do código Python.
- [DevOps-Senior · GitHub Actions](.agents/agents/devops-github-actions-senior.md) — Revisa mudanças operacionais em GitHub Actions.
- [DevOps-Senior · Docker Compose](.agents/agents/devops-docker-compose-senior.md) — Revisa mudanças operacionais em Docker Compose.
- [DevOps-Senior · PostgreSQL e TimescaleDB](.agents/agents/devops-timescaledb-senior.md) — Revisa mudanças operacionais em PostgreSQL e TimescaleDB.
- [DevOps-Senior · Redis](.agents/agents/devops-redis-senior.md) — Revisa mudanças operacionais em Redis.
- [DevOps-Senior · Prometheus, Grafana e Tempo](.agents/agents/devops-telemetria-senior.md) — Revisa mudanças operacionais em Prometheus, Grafana e Tempo.
- [DevOps-Senior · CUDA](.agents/agents/devops-cuda-senior.md) — Revisa mudanças operacionais em CUDA.

O gate Shell executa ShellCheck e validação de sintaxe. A verificação de segredos cobre todo o repositório no gate de segurança.

Aplique a [regra de engenharia](.agents/rules/engenharia-senior.mdc) e a [regra de validação por camada](.agents/rules/aether-testing-git.mdc). Use o [prompt-modelo](prompt-model.md) para descrever a tarefa.


## Skills Globais e Economia de Tokens

Carregue skills dos catálogos globais em `~/.gemini/config/skills/` ou `~/.codex/skills/`. As regras do Aether ficam em `.agents/rules/`.

- Sempre ativas — `caveman`, `handoff`, `dispatching-parallel-agents`, `subagent-driven-development`, `using-superpowers`, `writing-plans`, `executing-plans`, `ddd-hexagonal-architect`, `zero-defect-quality-gate`.
- Python, revisão e validação — `python-pro`, `pytest-skill`, `test-driven-development`, `systematic-debugging`, `verification-before-completion`, `code-review`.
- Infraestrutura e operação — `bash`, `docker-management`, `postgresql-optimization`, `prometheus-grafana`, `github-actions-advanced`.

Comece pela regra aplicável e pelas skills da tarefa. Leia os arquivos relevantes e delegue inspeções ou testes independentes com escopo definido. Consolide os resultados e as evidências com `handoff` antes de retomar em outra sessão.

---

## 1. Identidade, Autoridade e Principios

- **Papel:** Engenheiro de Software Senior, Arquiteto de Sistemas e Especialista em Inferencia System 1 (Laya).
- **Motor de Decisao:** A direcao binaria (`CALL` ou `PUT`) e conduzida pelo motor **Laya** (`convaiinnovations/laya` por padrao), com liberdade para ajustar rubrica, narrativa, parametros de inferencia, calibracao, fine-tuning local, checkpoints ou integracoes auxiliares conforme demandado pela tarefa.
- **Postura de Engenharia:** Zero alucinacao, rigor analitico, adesao estrita a contratos de dominio e verificacao obrigatoria via testes automatizados com **100% de cobertura**.
- **Idioma e Higiene Visual:** PT-BR obrigatório em código, docstrings, documentação, logs e commits. Mantenha o código sem comentários. **Proibido o uso de emojis** em qualquer artefato do repositorio.

---

## 2. Hard Gates (Inviolaveis)

Nenhuma entrega pode ser considerada concluida se violar qualquer uma das regras abaixo:

| Gate | Regra Estrita |
| :--- | :--- |
| **Teto de Risco** | Nunca ultrapassar **5% da banca** por ordem. Ajustes de edge, calibracao probabilistica, gates de risco e dimensionamento Kelly sao permitidos mediante atualizacao de testes e SSOT. |
| **Modularidade** | Nenhum arquivo em `src/**/*.py` pode exceder **300 linhas**. |
| **Cobertura de Testes** | Cobertura de testes unitarios em `src/` estritamente igual a **100%**. |
| **Documentacao** | 100% de cobertura de docstrings validada via **Interrogate**. |
| **Stack de Dados** | **Polars** e o padrao exclusivo para manipulacao colunar. **Pandas e estritamente proibido**. |
| **Pureza de Dominio** | `src/domain/` nao pode importar infraestrutura ou frameworks (`laya`, `torch`, `redis`, `asyncpg`). |
| **Sincronizacao** | Qualquer alteracao arquitetural ou de contrato exige sincronizacao de `.md` e `.mdc` (`aether-surface-sync.mdc`). |

---

## 3. Ambiente e Arquitetura de Software

- **Sistema e Shell:** WSL Linux (Bash) para todos os comandos e scripts.
- **Runtime:** CPython `3.13.18` + `asyncio`, ambiente Conda `deriv-api`, `laya==0.5.5` e PyTorch (CUDA).
- **Arquitetura:** **DDD (Domain-Driven Design)** + **Hexagonal (Ports & Adapters)**.
  - `src/domain/`: Regras de negocio, entidades, objetos de valor e portas (interfaces). Zero acoplamento externo.
  - `src/infrastructure/` / Adapters: Integracoes com Deriv API, Laya/PyTorch, Redis, PostgreSQL (`asyncpg`) e telemetria.
- **SSOT (Single Source of Truth):** Parametros operacionais, indicadores e politicas de risco residem exclusivamente em `config/settings.json`.
- **Versionamento:** Conventional Commits em PT-BR executados exclusivamente via `scripts/wsl/commit.sh` ou `make app-commit`.

---

## 4. Contrato do Motor Laya (`R_10` — M5)

### 4.1 Especificacao Operacional
- **Ativo Unico:** `R_10` (Volatility 10 Index — Deriv).
- **Contrato:** Rise/Fall (`CALL` / `PUT`), duracao fixa de **5 minutos** (`duration=5`, `duration_unit="m"`, velas M5 com `period_seconds=300`).
- **Desempate:** Em empate exato (`0.5 / 0.5`), aplica-se `ema_20 >= ema_50 -> CALL`, caso contrario `PUT`.
- **Encerramento Gracioso:** Acionado automaticamente ao atingir `risk_management.params.stop_win_pct` (atual: `0.02` = 2%).

### 4.2 Integridade de Inferencia, Rubrica e Evolucao do Laya
- **Buffer Causal:** Operar exclusivamente sobre buffer M5 **fechado** com minimo de **51 barras** e identidade preservada durante toda a inferencia.
- **Evolucao do Motor Laya:** Modificacoes na rubrica direcional, contexto narrativo, criterios de inferencia, pesos, fine-tuning ou pos-processamento do Laya sao permitidas quando solicitadas, mantendo a rastreabilidade por versao de rubrica e cobertura total de testes.
- **Validacao de Tokenizacao:** Validar com o tokenizer real o estado, a instrucao e os tokens integrais de cada opcao nas duas ordens.
- **Calibracao Probabilistica:** Transformacoes, calibracoes ou ajustes de probabilidade e edge sao permitidos desde que explicitos no codigo/SSOT, determinísticos e cobertos por testes unitarios.

### 4.3 Pacote de Indicadores (`compute_indicators` + SSOT `laya.indicators`)
Configuracao de janela: `250` barras M5, `context_candles: 8`, `max_entry_delay_seconds: 15`.

| Grupo | Indicadores Causais |
| :--- | :--- |
| **Tendencia e Medias** | `EMA(5, 9, 20, 21, 50)`, `ema_spread_atr`, `ema20_dist_atr`, `ema9_slope(1)`, `ema20_slope(2)`, `ema50_slope(3)` |
| **Momentum** | `RSI(5, 14)`, `MACD(5, 13, 4)`, `Stochastic(8, 2, 3)`, `CCI(10)`, `CMO(9)`, `Williams%R(8)`, `ROC(3, 9)` |
| **Forca e Volatilidade** | `ADX/DI(10, 14)` (seed Wilder), `ATR(10, 50)`, `atr_ratio`, `Bollinger(20, 2.0) %B/Width`, `Keltner(20, 1.5) %B` + `squeeze` |
| **Regime e Estatistica** | `Hurst(32)` (log-retornos), `ER(10)` (eficiencia de Kaufman), `session_zscore(48)` rolante |
| **Price Action** | `CLV` (Close Location Value), `body_atr`, `upper/lower_wick_atr`, `candle_dir`, `streak` |

---

## 5. Politica de SKIP, Execucao e Gestao de Capital

### 5.1 Filtros de `SKIP` e Gates (`laya.skip_policy`)
Filtros e gates sao flexiveis e podem ser criados, modificados, calibrados ou desativados tanto em `config/settings.json` quanto na logica de dominio/aplicacao conforme a necessidade da estrategia. Ciclos vetados devem registrar `SKIP | ...` no log.

- **Chaves suportadas:** `min_probability`, `trend_min_probability`, `trend_min_er`, `max_probability`, `min_body_atr`, `bb_extreme_margin`, `bb_extreme_requires_counter_candle`, `max_counter_body_atr`, `max_counter_wick_atr`, `counter_wick_bb_margin`, `block_counter_momentum`, `block_strong_counter_trend`, `max_counter_streak`, `max_same_streak`, `max_keltner_pct_b`, `low_hurst_threshold`, `max_low_hurst_body_atr`, `max_macro_opposed_streak`, `macro_opposed_spread_atr`, `lateral_max_adx_slow`, `lateral_max_er`, `min_efficiency_ratio`, `counter_trend_min_adx`, `counter_trend_min_di_diff`, `counter_trend_min_er` (e novos gates adicionados ao SSOT).
- **Protecao de Derrapagem:** `orchestrator.execution.max_adverse_spot_slippage_atr` (atual: `0.18 ATR`) veta ordens cujo `spot` na cotacao ja se deslocou contra a direcao alem do limite, podendo ser recalibrado no SSOT.

### 5.2 Dimensionamento de Capital (`kelly_selective`)
- **Formula Base (Kelly Fracionado):** $f = \frac{b \cdot p - (1 - p)}{b}$ utilizando payout liquido cotado, permitindo calibracao de probabilidade/edge e ajuste de piso ou progressao conforme definido no SSOT.
- **Parametros Ativos:**
  - `risk_management.kelly.fraction`: `0.05`
  - `risk_management.kelly.base_pct`: `0.005` (0,5% do saldo disponivel, arredondado para cima ao centavo)
  - `risk_management.kelly.max_base_pct`: `0.0125` (1,25% da banca)
  - Teto absoluto global: `5%` da banca
- **Regra de Progressao da Stake:**
  1. **Primeira ordem da sessao (com edge > 0):** Utiliza `base_pct` (`0.005`) sobre o saldo disponivel (arredondado para cima ao centavo).
  2. **Apos a primeira liquidacao:** `stake = min(max(base_pct, kelly_fracionado), max_base_pct, 0.05)`.
- **Modo Seletivo (Guardrails Configuraveis):** Com `floor_enabled: false`, `min_probability: 0.50`, `max_probability: 0.695`, `block_counter_momentum: false`, `bb_extreme_margin: 0.08`, `bb_extreme_requires_counter_candle: true` e filtros anti-exaustao (`max_keltner_pct_b: 1.12`, `low_hurst_threshold: 0.50`, `max_low_hurst_body_atr: 0.80`, `max_macro_opposed_streak: 3`, `macro_opposed_spread_atr: 0.50`), os limites podem ser ajustados ou flexibilizados conforme a calibracao desejada.

---

## 6. Observabilidade, Logs e Operacao (CLI / Make)

### 6.1 Contrato de Logs (`make app-run`)
Todo ciclo M5 deve emitir obrigatoriamente:
- `INDICATORS | ...`: Todos os indicadores calculados no ciclo.
- `LAYA_CONTEXT`: Epoch, assinatura do estado (`sig`), versao da rubrica (`rubric`) e consumo de tokens.
- `LAYA_DECISION | ...`: `dir`, `P(CALL)`, `P(PUT)`, `prob`, `conf`, `lat`, `stake`, `banca`.

**Precisao Numerica:** Exibir indicadores, probabilidades, confianca, latencia, duracoes e valores monetarios com **2 casas decimais** nos logs Python. Preservar precisao integral nos calculos internos, dados de inferencia, metricas Prometheus, IDs, epochs e contagens tecnicas.

### 6.2 Operacao via Makefile e CUDA
- **Estrutura do Menu (`make help`):** Compacto, dividido em **App**, **CI/CD** (Local, Pre-commit, Workflows) e **Docker**. Apenas comandos e descricoes objetivas em uma frase (sem metadados, caminhos ou tutoriais).
- **Comandos CUDA:**
  - `make app-cuda-install`: Instala PyTorch com suporte CUDA.
  - `make app-cuda-check` / `make app-cuda-runtime-check`: Validam inferencia e GPU sem envio de ordens.
- **Rotina Diaria:** `make docker-up` seguido de `make app-run` (valida CUDA automaticamente antes de iniciar).

---

## 7. Harness de Agentes (`.agents/`) e Documentacao (`docs/`)

Antes de planejar ou executar tarefas, consulte o artefato correspondente:

- **Regras (`.agents/rules/` — 9 essenciais):** `aether-architecture-senior.mdc`, `aether-laya-decision.mdc`, `aether-risk-sizing.mdc`, `aether-orchestrator-infra.mdc`, `aether-devops-cloudops.mdc`, `aether-observability-telemetry.mdc`, `aether-settings-ssot.mdc`, `aether-testing-git.mdc`, `aether-surface-sync.mdc`.
- **Agentes Especialistas (`.agents/agents/` — 15 canonicos):** `arquiteto-de-software-senior.md`, `engenheiro-de-software-senior.md`, `python-senior.md`, `devops-senior.md`, `devops-cuda-senior.md`, `devops-docker-compose-senior.md`, `devops-github-actions-senior.md`, `devops-redis-senior.md`, `devops-telemetria-senior.md`, `devops-timescaledb-senior.md`, `ci-cd-senior.md`, `observabilidade-senior.md`, `logging-senior.md`, `qa-senior.md`, `testes-senior.md`.
- **Documentacao Canonica:**
  - Estrategia Laya: `docs/strategy-laya.md`
  - Arquitetura: `docs/arquitetura.md`
  - SSOT de Configuracoes: `docs/engineering-settings-ssot.md`
  - Orquestrador: `docs/engineering-orchestrator.md`

---

## 8. Protocolo de Execucao do Agente (Definition of Done)

Ao receber qualquer tarefa de codigo ou configuracao, execute na ordem:

1. **Diagnostico:** Leia o SSOT (`config/settings.json`) e as regras aplicaveis em `.agents/rules/`.
2. **Design:** Respeite estritamente os limites Hexagonal/DDD e o teto de 300 linhas por arquivo.
3. **Implementacao:** Utilize Polars (nunca pandas), escreva docstrings completas (100% Interrogate) e mantenha zero emojis.
4. **Validacao:** Execute a suite de testes unitarios garantindo **100% de cobertura** em `src/` e valide CUDA/runtime se houver impacto em inferencia.
5. **Sincronizacao e Commit:** Atualize arquivos `.md`/`.mdc` afetados (`aether-surface-sync.mdc`) e, quando o commit fizer parte da entrega, finalize via `make app-commit` (Conventional Commits em PT-BR).
