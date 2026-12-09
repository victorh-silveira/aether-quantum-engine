# Prompt-modelo de engenharia

## Pedido

- Objetivo e comportamento esperado: <descreva o resultado para o usuário>.
- Escopo e restrições: <indique componentes, contratos e limites>.
- Critérios de aceite: <dê um exemplo de entrada, saída e condição de falha>.

## Instruções para o agente

1. Leia o [contrato do projeto](AGENTS.md) e as instruções do diretório afetado. Consulte o catálogo de perfis no contrato e aplique a regra e a skill pertinentes em `.agents/`.
2. Siga a entrada pública até o domínio e os adaptadores. Localize as regras de negócio no domínio, coordene o fluxo na aplicação e mantenha persistência, rede e telemetria nas fronteiras previstas pelo projeto. Preserve o composition root local.
3. Para uma mudança de comportamento, demonstre a regressão com um teste determinístico e valide a correção pela entrada usada pelos consumidores. Observe as metas locais de cobertura, tipagem e qualidade.
4. Para uma mudança operacional, identifique a stack responsável, o estado persistente afetado, o sinal de saúde e o caminho de recuperação. Revise os eventos de diagnóstico quanto a correlação e exposição de dados.
5. Use o perfil CI/CD-Senior e execute `make ci-local` para validar os mesmos gates exigidos no GitHub. Execute as verificações adicionais aplicáveis no ambiente indicado em AGENTS.md. Sincronize documentação, regras e skills quando um contrato mudar.

## Bootstrap de projeto

Ao iniciar um projeto, identifique primeiro o domínio, os pontos de entrada e as integrações previstas. Registre no AGENTS.md local as fronteiras, a configuração, o ambiente e os comandos de verificação. Comece com um fluxo completo e seu teste. Cadastre em .agents/ os perfis responsáveis pelas stacks adotadas.

## Entrega

Informe o comportamento entregue, os arquivos relevantes, os comandos executados e seus resultados. Identifique verificações pendentes e o impacto de cada uma.
