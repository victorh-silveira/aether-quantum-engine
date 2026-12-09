# Convenções do repositório

## Arquivos versionados

- Use `.gitignore` para ambientes virtuais, caches, credenciais e saídas locais. Mantenha modelos como `.env.example`, fixtures e lockfiles necessários à reprodução da stack.
- Mantenha os perfis, regras e skills compartilhados em `.agents/agents/`, `.agents/rules/` e `.agents/skills/`. Verifique se as instruções de cada projeto estão registradas em [AGENTS.md](../AGENTS.md).
- Use `.gitattributes` para normalizar texto em LF. Scripts Batch e PowerShell usam CRLF no checkout. Assets e bancos binários têm normalização de texto desativada.

## Ferramentas de qualidade e empacotamento

- Mantenha a base do `.dockerignore` comum. Registre as exclusões próprias da imagem na seção de contexto do projeto. Arquivos `.env`, mesmo os exemplos, ficam fora do contexto e podem continuar versionados onde servem de documentação.
- Configure o Vulture em `[tool.vulture]` no `pyproject.toml`. Registre no projeto os caminhos de análise, o limite de confiança e as referências de uso dinâmico que o scanner precisa conhecer.
- Execute o Gitleaks com o `.gitleaks.toml` da raiz e as regras oficiais habilitadas. Registre exceções locais no arquivo de configuração.

## Documentação

- Use [README.md](README.md) como índice técnico. Registre fronteiras em [arquitetura](arquitetura.md), caminhos em [estrutura](structure.md) e a relação entre instruções, perfis e verificações em [cobertura do harness](agent-coverage.md).
- Atualize os guias afetados junto com mudanças de comando, contrato, arquitetura ou operação. Valide os links relativos e preserve o histórico em [CHANGELOG.md](CHANGELOG.md).
- Reproduza os gates de entrega com `make ci-local`. Use `make clean-workspace AREA=python STAGE=test` para executar o teste Python isoladamente.
