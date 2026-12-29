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

- Sempre ativas — `caveman`, `handoff`, `dispatching-parallel-agents`, `subagent-driven-development`, `using-superpowers`, `writing-plans`, `executing-plans`, `domain-driven-design`.
- Python, revisão e validação — `python-pro`, `pytest-skill`, `test-driven-development`, `systematic-debugging`, `verification-before-completion`, `code-review`.
- Infraestrutura e operação — `bash`, `docker-management`, `postgres-ops`, `prometheus-grafana`, `github-actions`.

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
| **Proibicao de Stop Loss** | Nunca inserir stop loss (por sessao, data/dia, horario, drawdown, perdas consecutivas/cooldown ou limite de trades) em codigo, SSOT ou testes. |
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

## 4. Contrato do Motor Laya (`R_10` — M1)

### 4.1 Especificacao Operacional
- **Ativo Unico:** `R_10` (Volatility 10 Index — Deriv).
- **Contrato:** Rise/Fall (`CALL` / `PUT`), duracao fixa de **1 minuto** (`duration=1`, `duration_unit="m"`, velas M1 com `period_seconds=60`).
- **Desempate:** Em empate exato (`0.5 / 0.5`), aplica-se `ema_20 >= ema_50 -> CALL`, caso contrario `PUT`.
- **Encerramento Gracioso:** Acionado automaticamente ao atingir `risk_management.params.stop_win_pct` (atual: `0.02` = 2%).

### 4.2 Integridade de Inferencia, Rubrica e Evolucao do Laya
- **Buffer Causal:** Operar exclusivamente sobre buffer M1 **fechado** com minimo de **51 barras** e identidade preservada durante toda a inferencia.
- **Evolucao do Motor Laya:** Modificacoes na rubrica direcional, contexto narrativo, criterios de inferencia, pesos, fine-tuning ou pos-processamento do Laya sao permitidas quando solicitadas, mantendo a rastreabilidade por versao de rubrica e cobertura total de testes.
- **Validacao de Tokenizacao:** Validar com o tokenizer real o estado, a instrucao e os tokens integrais de cada opcao nas duas ordens.
- **Calibracao Probabilistica:** Transformacoes, calibracoes ou ajustes de probabilidade e edge sao permitidos desde que explicitos no codigo/SSOT, determinísticos e cobertos por testes unitarios.

### 4.3 Pacote de Indicadores (`compute_indicators` + SSOT `laya.indicators`)
Configuracao de janela: `250` barras M1, `context_candles: 6`, `laya.entry_window_seconds: 15`.

Use os períodos de `laya.indicators` em número de barras M1. O bloco preserva a parametrização histórica de M5. Os campos legados do snapshot mantêm a compatibilidade com consumidores existentes.

---

## 5. Politica de SKIP, Execucao e Gestao de Capital

### 5.1 Filtros de `SKIP` e Gates (`laya.skip_policy`)
Filtros e gates sao flexiveis e podem ser criados, modificados, calibrados ou desativados tanto em `config/settings.json` quanto na logica de dominio/aplicacao conforme a necessidade da estrategia. Ciclos vetados devem registrar `SKIP | ...` no log.

- **Chaves suportadas:** `min_probability`, `trend_min_probability`, `trend_min_er`, `max_probability`, `min_body_atr`, `bb_extreme_margin`, `bb_extreme_requires_counter_candle`, `max_counter_body_atr`, `max_counter_wick_atr`, `counter_wick_bb_margin`, `block_counter_momentum`, `block_strong_counter_trend`, `max_counter_streak`, `max_same_streak`, `max_keltner_pct_b`, `low_hurst_threshold`, `max_low_hurst_body_atr`, `max_macro_opposed_streak`, `macro_opposed_spread_atr`, `lateral_max_adx_slow`, `lateral_max_er`, `min_efficiency_ratio`, `counter_trend_min_adx`, `counter_trend_min_di_diff`, `counter_trend_min_er` (e novos gates adicionados ao SSOT).
- **Protecao de Derrapagem:** `orchestrator.execution.max_adverse_spot_slippage_atr` (atual: `0.15 ATR`) veta ordens cujo `spot` na cotacao ja se deslocou contra a direcao alem do limite, podendo ser recalibrado no SSOT.

### 5.2 Dimensionamento de Capital (`kelly_selective`)

A ausência de `laya.execution_mode` usa `shadow`. O SSOT seleciona `demo_probe` em WSS demo USD. Sem manifesto, o perfil `demo-live` aplica Recovery `loss_plus_win`, gate de duas perdas virtuais consecutivas e corte de escore de 51%. Os estudos formais usam manifesto M1 compatível e stake de US$ 1. A confirmação em `kelly` exige EV estritamente positivo na proposta final com o limite inferior calibrado.
- **Formula Base (Kelly Fracionado):** $f = \frac{b \cdot p - (1 - p)}{b}$ utilizando payout liquido cotado, permitindo calibracao de probabilidade/edge e ajuste de piso ou progressao conforme definido no SSOT.
- **Parametros Ativos:**
  - `risk_management.kelly.fraction`: `0.05`
  - `risk_management.kelly.base_pct`: `0.005` (0,5% do saldo disponivel, arredondado para cima ao centavo)
  - `risk_management.kelly.max_base_pct`: `0.0125` (1,25% da banca)
  - Teto absoluto global: `5%` da banca
- **Regra de Progressao da Stake:**
  1. **Primeira ordem da sessao (com edge > 0):** Utiliza `base_pct` (`0.005`) sobre o saldo disponivel (arredondado para cima ao centavo).
  2. **Apos a primeira liquidacao:** `stake = min(max(base_pct, kelly_fracionado), max_base_pct, 0.05)`.
- **Modo seletivo:** respeite os filtros técnicos de `laya.skip_policy` quando habilitados. A operação demo usa os limites de `laya.virtual_loss` e a proposta final deve caber no menor alvo entre o dimensionamento recalculado e 5% da banca.

---

## 6. Observabilidade, Logs e Operacao (CLI / Make)

### 6.1 Contrato de Logs (`make app-run`)
Todo ciclo M1 deve emitir obrigatoriamente:
- `INDICATORS | ...`: Todos os indicadores calculados no ciclo.
- `LAYA_CONTEXT`: Epoch, assinatura do estado (`sig`), versao da rubrica (`rubric`) e consumo de tokens.
- `LAYA_DECISION | ...`: `dir`, `score_call`, `score_put`, `score_lado` e `conf`. A linha de dimensionamento registra `lat`, `stake_estimada` e `banca`.

**Precisao Numerica:** Exibir indicadores, probabilidades, confianca, latencia, duracoes e valores monetarios com **2 casas decimais** nos logs Python. Preservar precisao integral nos calculos internos, dados de inferencia, metricas Prometheus, IDs, epochs e contagens tecnicas.

### 6.2 Operacao via Makefile e CUDA
- **Estrutura do Menu (`make help`):** Compacto, dividido em **App - Opcoes Binarias**, **App - Forex**, **App - Ambiente**, **Qualidade & CI/CD**, **GPU / Rust** e **Docker**. Apenas comandos e descricoes objetivas em uma frase.
- **Frentes Operacionais Ativas:**
  - **Modo Dual D1 (Recomendado · Meta 0,45%–0,50%/pregão):** execute `make app-binary` e `make app-forex` em dois terminais simultâneos (`base 2,5%` -> `Paroli 3x` até teto `5%`).
  - **Opcoes Binarias (Deriv WSS · Bolsas Reais D1):** `make app-binary` (`OTC_NDX,OTC_DJI,OTC_GDAXI,OTC_N225,OTC_FTSE`, `|Z| > 2.0`, expiracao `3d` com fallback `3d..5d`, gate de payout `>= 80%`, `Paroli 3x` base `2,5%` com teto `5%`) e `make app-binary-paper`.
  - **Forex (Deriv MT5 · D1):** `make app-forex` (`EURUSD,USDCHF,EURGBP,CADCHF,CHFJPY,USDJPY,GBPUSD`, `|Z| > 2.0`, `TP 2.0 ATR / SL 1.0 ATR`, `Paroli 3x` base `2,5%` com teto `5%`), `make app-forex-paper`, `make app-forex-train` e `make app-forex-recon`.
- **Comandos CUDA:**
  - `make app-cuda-install`: Instala PyTorch com suporte CUDA.
  - `make app-cuda-check` / `make app-cuda-runtime-check`: Validam inferencia e GPU sem envio de ordens.
- **Rotina Diaria:** `make docker-up` (ou `make docker-reset` para start limpo) seguido de `make app-binary` ou `make app-forex` (validam CUDA automaticamente antes de iniciar).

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

No perfil `demo-live` M1, `orchestrator.execution.retry_slippage_once` permite uma nova cotação no tick seguinte apenas se o score superar o equilíbrio do payout. O adaptador revalida a conta, o prazo de 15 s, o saldo, o payout, a stake e a derrapagem de 0,15 ATR antes de reservar a intenção. Um tick repetido ou ainda adverso cancela a entrada. A recotação não reenvia compras. O contexto do Laya preserva três casas decimais nos preços, corpos, pavios e variações das velas do R_10. Os logs de indicadores continuam com duas casas. Os scores direcionais não são probabilidades calibradas de vitória.

Em M1, o Recovery permanece ativo com teto de 1% do saldo por ordem de recuperação. Perdas acumuladas e queda desde o pico não interrompem compras. A base de 0,5%, o stop win de 2% e o gate 2/2 permanecem ativos.
