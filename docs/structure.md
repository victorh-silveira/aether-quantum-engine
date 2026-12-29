# Estrutura do Repositorio

Organizacao canonica do Aether Quantum Engine (`v6.0.0`, branch `main`), desenhada para navegacao clara sem aninhamento redundante de pastas:

```text
aether-quantum-engine/
├── .agents/                    # Harness de agentes (agents/, rules/, skills/, mcp.json)
├── .github/                    # Workflows CI/CD e composite actions
├── config/                     # SSOT (settings.json, python.json) e models/ (5 Forex H1 + r10_m1_v1/)
├── docs/                       # Documentacao tecnica, playbooks e CHANGELOG.md
├── infra/                      # README.md + docker/ (Redis, TimescaleDB, MinIO, Prometheus, Grafana, Tempo, SQL 002..011)
├── linters/                    # Commitlint, semantic-release (releaserc.json) e git-hooks
├── native/aether_core/         # Extensao nativa Rust (PyO3 / maturin)
├── scripts/
│   ├── operations/             # QA e manutencao (clean_workspace.py, qa/, ensure_timescale.py)
│   ├── qa/                     # Sincronizacao de docs (sync_docs.py)
│   └── wsl/                    # Automacoes WSL (commit.sh, setup.sh, clean_env.sh)
├── src/
│   ├── domain/                 # Nucleo puro DDD (decision/, indicators/, models/, risk/, services/, symbols/)
│   ├── application/            # Portas outbound/linear_broker, orquestracao M1 e linear_runner.py
│   ├── infrastructure/         # Deriv API/WSS, brokers/ (MT5/Paper), inferencia Laya, Rust bridge, Redis, Timescale, OTel
│   ├── presentation/           # Loggers estruturados em terminal e arquivo (sem emojis)
│   └── shared/                 # Utilidades compartilhadas (asyncio_runner, paths, settings_io)
├── tests/                      # Suites unitarias, integracao e gates DDD (100.00% cobertura em src/)
├── tools/                      # Runners D1 (run_binary_d1.py, run_linear.py), treino/recon MT5 e probes CUDA/Deriv
├── AGENTS.md                   # Ponto de entrada soberano para agentes e desenvolvedores
├── Makefile                    # Comandos padronizados (App, CI/CD, Docker)
├── pyproject.toml              # Metadados v6.0.0, Ruff, Pytest, Interrogate e Vulture
├── README.md                   # Visao geral executiva e arquitetura
└── run.py                      # Ponto de entrada principal (make app-run)
```

O Makefile encaminha `AETHER_NEW_SESSION` pelo WSLENV ao Python do motor. O módulo de aplicação `account_session.py` coordena a troca e o adaptador Redis mantém o histórico por conta.
