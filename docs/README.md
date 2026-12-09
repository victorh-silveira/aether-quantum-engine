# Documentação técnica do Aether Quantum Engine

Motor assíncrono de inferência Laya, com execução no host e serviços de dados e telemetria em Docker.

## Por onde começar

- [README do projeto](../README.md)
- [Arquitetura](arquitetura.md)
- [Estrutura do repositório](structure.md)
- [Convenções do repositório](repository-conventions.md)
- [Scripts](../scripts/README.md) e [ferramentas](../tools/README.md)

## Harness de IA

- [Contrato do projeto](../AGENTS.md)
- [Prompt-modelo compartilhado](../prompt-model.md)
- [Cobertura de agentes e gates de CI](agent-coverage.md)

## Engenharia e qualidade

- [Arquitetura sênior e execução no host](engineering-architecture-senior.md)
- [Padrões de engenharia](engineering-standards.md)
- [Runtime CPython](engineering-python-313-runtime.md)
- [Dependências Python](engineering-python-deps.md)
- [Manutenção do repositório](engineering-repo-hygiene.md)
- [Sincronização de código, contratos e documentação](engineering-surface-sync.md)
- [Fonte de configuração](engineering-settings-ssot.md)

## Operação e infraestrutura

- [Orquestrador e ciclo M5](engineering-orchestrator.md)
- [Liquidação de contratos](engineering-settlement.md)
- [Ambiente Docker](infra-docker.md)
- [DevOps e CloudOps](engineering-devops-cloudops-senior.md)
- [Observabilidade](engineering-observability.md)
- [Inventário de logs](engineering-logging-inventory.md)
- [Integração do Aether com a Deriv](deriv-api-aether.md)
- [Referência da Deriv API](deriv-api.md)

## Estratégia e pesquisa

- [Estratégia Laya System 1](strategy-laya.md)
- [Playbook de execução](binary-senior-playbook.md)
- [Diretrizes de negociação e inferência](llm-trading-doctrine.md)
- [Arquitetura Medallion](medallion.md)
- [Tamanho de amostra e lei dos grandes números](sample-size-lln.md)
- [Pesquisa sobre frequência da estratégia](strategy-frequency-research.md)
- [Validação da rubrica Laya](validacao-rubrica-laya.md)

## Histórico

- [Changelog](CHANGELOG.md)
