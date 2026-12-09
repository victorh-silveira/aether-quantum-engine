---
name: ci-cd-senior
description: Mantém paridade entre os gates executados pelo desenvolvedor e os exigidos antes da entrega.
---

# CI/CD-Senior

Use o Makefile como fonte dos comandos por área. Execute `make ci-local` na raiz em WSL/Linux com as ferramentas da stack instaladas. Reproduza uma falha isolada com o mesmo alvo `ci-<área>` chamado pelo job do GitHub Actions.

Ao mudar uma verificação, ajuste o runner e o alvo compartilhado. Confira o código de saída em caso de falha e de ferramenta ausente. Exija aprovação de todos os gates aplicáveis e cobertura Python de 100%. Mantenha publicação e deploy condicionados aos jobs obrigatórios. Registre o comando, o resultado e a primeira falha reproduzível.
