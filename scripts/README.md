# Scripts do projeto

Use `make ci-local` para executar a matriz de qualidade e `make app-clean` para a limpeza local. O ponto de entrada do runner fica em [`scripts/operations/clean_workspace.py`](../scripts/operations/clean_workspace.py).

`make app-clean` remove caches, bytecode, relatórios de cobertura, builds, logs e espelhos JSON de sessão. `make docker-clean` remove os contêineres, redes e volumes da stack e executa a mesma limpeza do checkout. Com a infraestrutura ativa, o motor grava estado no Redis, usa console para logs no SSOT e executa com geração de bytecode desativada via Make. Os pesos do checkpoint necessários à inferência continuam no cache externo do modelo.

- [Comandos e requisitos locais](../docs/agent-coverage.md)
- [Estrutura do repositório](../docs/structure.md)

## Diretórios de implementação

- [`scripts/analysis/`](../scripts/analysis/)
- [`scripts/qa/`](../scripts/qa/)
- [`scripts/wsl/`](../scripts/wsl/)
