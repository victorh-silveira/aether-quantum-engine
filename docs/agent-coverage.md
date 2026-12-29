# Matriz de Cobertura de Agentes (100%)

Cada superficie tecnica do Aether Quantum Engine possui cobertura enxuta e estrita formada por **documentacao tecnica + regra (.mdc) + habilidade (skill)**. O ponto de entrada soberano e o [`AGENTS.md`](../AGENTS.md).

O harness de agentes reside na pasta [`.agents/`](../.agents/).

A matriz valida os nomes da seção **Skills Globais e Economia de Tokens** em [AGENTS.md](../AGENTS.md#skills-globais-e-economia-de-tokens), além de regras e links versionados. Execute `pytest tests/unit/repo/test_agent_coverage_matrix.py -q` em qualquer checkout. Para verificar também a instalação física de todos os `SKILL.md` declarados, defina `AGENT_GLOBAL_SKILLS_DIR` com a raiz do catálogo global acessível ao Python que executa o teste.

## Matriz

| Superficie | Doc | Rule (`.agents/rules/`) | Skills globais |
|------------|-----|-------------------------|---------------------------|
| Engenharia por camada | [Contrato do projeto](../AGENTS.md) | `engenharia-senior.mdc` + `aether-testing-git.mdc` | `verification-before-completion`, `test-driven-development`, `systematic-debugging` |
| Arquitetura senior, DDD puro, CPython 3.13, Polars e Rust | [engineering-architecture-senior.md](engineering-architecture-senior.md) + [arquitetura.md](arquitetura.md) | `aether-architecture-senior.mdc` | `python-pro`, `systematic-debugging` |
| Motor continuo Laya System 1 (`R_10` M5, GPU CUDA) | [strategy-laya.md](strategy-laya.md) + [arquitetura.md](arquitetura.md) | `aether-laya-decision.mdc` | `domain-driven-design`, `python-pro` |
| Indicadores multiescala M5 (`laya.indicators`) | [strategy-laya.md](strategy-laya.md) | `aether-laya-decision.mdc` + `aether-architecture-senior.mdc` | `domain-driven-design`, `python-pro` |
| Gestao de risco (`kelly_selective`), `skip_policy` e slippage | [strategy-laya.md](strategy-laya.md) + [binary-senior-playbook.md](binary-senior-playbook.md) | `aether-risk-sizing.mdc` + `aether-observability-telemetry.mdc` | `code-review`, `systematic-debugging` |
| Orquestrador M5 e Deriv WSS / reconciliacao | [engineering-orchestrator.md](engineering-orchestrator.md) + [deriv-api-aether.md](deriv-api-aether.md) | `aether-orchestrator-infra.mdc` | `python-pro`, `systematic-debugging` |
| Settlement Redis ZSET e TimescaleDB | [engineering-settlement.md](engineering-settlement.md) | `aether-orchestrator-infra.mdc` | `python-pro`, `systematic-debugging` |
| Observabilidade e Telemetria (Prometheus, Tempo, Grafana, Logs) | [engineering-observability.md](engineering-observability.md) + [engineering-logging-inventory.md](engineering-logging-inventory.md) | `aether-observability-telemetry.mdc` | `prometheus-grafana`, `verification-before-completion` |
| DevOps, CloudOps e Infra Docker (6 containers, SQL, CI/CD) | [infra-docker.md](infra-docker.md) + [engineering-devops-cloudops-senior.md](engineering-devops-cloudops-senior.md) | `aether-devops-cloudops.mdc` | `docker-management`, `postgres-ops` |
| Settings SSOT (`config/settings.json`) | [engineering-settings-ssot.md](engineering-settings-ssot.md) | `aether-settings-ssot.mdc` | `test-driven-development`, `verification-before-completion` |
| QA Senior, Tester Senior (100% cov), lint e commits PT-BR | [engineering-standards.md](engineering-standards.md) + [WORKFLOWS.md](../.github/workflows/WORKFLOWS.md) | `aether-testing-git.mdc` | `github-actions`, `verification-before-completion` |
| Validação pareada das rubricas do Laya | [Protocolo, reprodução e coleta em sombra](validacao-rubrica-laya.md) | `aether-laya-decision.mdc` | `code-review`, `systematic-debugging` |
| Revisao de sessao e auditoria estatistica | [llm-trading-doctrine.md](llm-trading-doctrine.md) + [sample-size-lln.md](sample-size-lln.md) | `aether-risk-sizing.mdc` + `aether-observability-telemetry.mdc` | `code-review`, `systematic-debugging` |
| Sincronizacao obrigatoria de `.md` e `.mdc` | [engineering-surface-sync.md](engineering-surface-sync.md) | `aether-surface-sync.mdc` | `writing-plans`, `verification-before-completion` |
| Execucao D1 (Binarias Bolsas WSS e Forex MT5) | [strategy-laya.md](strategy-laya.md) + [structure.md](structure.md) | `aether-architecture-senior.mdc` + `aether-risk-sizing.mdc` | `domain-driven-design`, `python-pro`, `verification-before-completion` |

## Rules alwaysApply

Todas as rules em `.agents/rules/*.mdc` estao com `alwaysApply: true`.

A revisão de frequência usa o [replay pareado de política](validacao-rubrica-laya.md) e os motivos econômicos no log do orquestrador.

A comparação direcional entre fechamentos está documentada no [protocolo de validação](validacao-rubrica-laya.md#comparação-direcional).

A recotação conservadora do Kelly tem regressões no módulo `test_laya_final_quote.py` e o contrato está descrito no [guia do orquestrador](engineering-orchestrator.md).

O histórico do [Keltner isolado em sombra](validacao-rubrica-laya.md#keltner-isolado-em-sombra) documenta a comparação de pesquisa.

A regra de stake inicial e sua revalidação estão cobertas nos testes de Kelly e de proposta final.

A suite `tests/unit/application/test_doctrine_settings_ssot.py` valida diretamente ativo, horizonte M5 e invariantes de risco do JSON versionado.

## Perfis de engenharia

O [catálogo em AGENTS.md](../AGENTS.md#perfis-e-fluxo-de-trabalho) relaciona responsabilidades e stacks locais. A [regra comum](../.agents/rules/engenharia-senior.mdc) e a [regra de testes e validação](../.agents/rules/aether-testing-git.mdc) orientam a verificação por camada.

O [CI/CD-Senior](../.agents/agents/ci-cd-senior.md) verifica a paridade entre `make ci-local` e os jobs obrigatórios do GitHub Actions.

## Execução do CI local

A triagem do Gitleaks registrou em [`.gitleaksignore`](../.gitleaksignore) o fingerprint de um marcador de autenticação de documentação histórica e os dois fingerprints de uma credencial antiga usada em scripts de smoke test. O responsável confirmou a rotação da credencial. As exceções se aplicam somente a essas ocorrências históricas.

O teste de integração Python inicia Redis, TimescaleDB e MinIO com a configuração do perfil `core`. Ele usa um projeto Compose temporário, sem portas publicadas, aguarda os três healthchecks e remove os recursos de teste. O teste do tokenizer usa a mesma revisão no ambiente local e no CI e pode baixar os dois arquivos necessários na primeira execução.

Para executar uma única etapa do runner, use `make clean-workspace AREA=python STAGE=test`. O Makefile resolve o caminho do script no projeto.

Na raiz do projeto, execute `make ci-local` em WSL/Linux. Cada job remoto chama o mesmo alvo de área disponível no Makefile. Para reproduzir apenas o job Python, execute `make ci-python`. A variável `CI_PYTHON` permite indicar o executável do ambiente. O verificador de paridade bloqueia divergências entre o conjunto local e as dependências da publicação.

Use o ambiente Python declarado em `config/python.json`, Docker Compose, Hadolint, Trivy, ShellCheck, Rust com rustfmt e Clippy, cargo-audit e actionlint. Os perfis `core` e `telemetry` participam do build local do Compose. Para verificar o intervalo de commits de um PR contra a referência local da branch principal, use `COMMIT_BASE=origin/main make ci-commitlint`.

Os alvos `app-lint`, `app-validate`, `app-security`, `app-test` e `app-build` chamam a mesma matriz de gates que os jobs do GitHub Actions. A matriz fica no `Makefile` e o contrato comum em `linters/quality.mk`. Uma etapa isolada pode ser executada com `make clean-workspace AREA=python STAGE=test`.

O hook de pre-commit executa `make ci-quality` em todo commit. O hook de commit-msg valida a mensagem. Use `make app-clean` para limpar o workspace explicitamente.

O gate Python exige 100% de cobertura de linhas. A medição adicional de branches em 9 de dezembro de 2026 encontrou 157 caminhos sem cobertura de 2.566 e resultado combinado de 98,57%.

O CI valida os commits e o título do PR com a configuração de Commitlint do repositório. Editar o título dispara uma nova verificação. O título precisa atender às regras de assunto, tipo e escopo. O corpo continua sujeito às regras próprias dos commits.

A validação da sessão M1 cobre retomada por conta, arquivamento e continuidade do Recovery. Confira os testes `test_account_session.py`, `test_shutdown_retry.py` e `test_rise_fall_replay.py` ao revisar mudanças nesses contratos.
