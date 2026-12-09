---
name: validacao-por-camada
description: Seleciona e executa verificações por camada quando uma mudança afeta um contrato ou fluxo entre componentes.
---

# Validação por camada

1. Localize o ponto de entrada, o caso de uso e a porta envolvida no diff. Registre qual resultado o consumidor espera.
2. Teste invariantes do domínio com entradas locais. Exercite a aplicação com adaptadores simulados e valide o contrato de integração na fronteira que mudou.
3. Use este cenário quando a alteração atingir o fluxo correspondente. Valide decisão e reconciliação com eventos de sessão gravados e sem ordens reais.
4. Consulte o Makefile e o AGENTS.md. Execute os gates aplicáveis, incluindo `make app-test` para mudanças de comportamento. Associe cada critério ao teste, resultado e eventual limitação.
