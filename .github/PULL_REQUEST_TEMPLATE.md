## Resumo da Mudanca

<!-- Descreva o que muda e por que (1-3 bullets). -->

## Crivo de Higiene e Arquitetura

| Vetor | OK? | Notas |
|-------|-----|-------|
| Dead code | | `vulture` 100 + allowlist; sem parametros/imports mortos |
| Feature flags | | Temporarias em `TEMPORARY_FLAGS` com expiry; sem bifurcar legado |
| Async leaks | | Sem `create_task` orfao; usar `TaskGroup`/supervisor |
| Redis TTL | | TTL apenas em efemeros (`bar_sig`/`market_sig`); settlement ZSET sem TTL |
| DB / I/O | | Sem indice/chunk/policy sem mandato; sem `requests`/`pandas`/`print` no motor |

## Checklist de Engenharia

- [ ] Arquitetura respeitada (DDD / Clean Architecture — dominio puro sem imports de infra).
- [ ] Testes automatizados adicionados/atualizados e cobertura em 100%.
- [ ] Commits e titulo do PR seguem Conventional Commits em PT-BR (`linters/commitlint.config.mjs`).
- [ ] Gates locais executados (`make ci-local`).
- [ ] Documentacao em `docs/` e `.agents/` sincronizada (se aplicavel).
