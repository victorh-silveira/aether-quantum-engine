## [6.13.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.12.0...v6.13.0) (2026-12-10)

### Funcionalidades

* **engine:** calibrar corte dinamico por regime e guardrails anti-exaustao ([bf4f1ae](https://github.com/victorh-silveira/aether-quantum-engine/commit/bf4f1ae494c74e3b0088ba2e5467e838d5c5e158))

## [6.12.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.11.0...v6.12.0) (2026-12-10)

### Funcionalidades

* **engine:** ativar filtros de skip, edge positivo e recovery amortizado ([31496aa](https://github.com/victorh-silveira/aether-quantum-engine/commit/31496aa9356a203bc5b8fc206fb66b444adff53d))

## [6.11.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.10.0...v6.11.0) (2026-12-10)

### Funcionalidades

* **risk:** parametrizar edge minimo do kelly em settings ([99cd189](https://github.com/victorh-silveira/aether-quantum-engine/commit/99cd18911c350e989334b84010cce23f20e2022e))

## [6.10.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.9.1...v6.10.0) (2026-12-10)

### Funcionalidades

* **config:** otimizar kelly, filtros de pulo e tolerancia de derrapagem ([de70326](https://github.com/victorh-silveira/aether-quantum-engine/commit/de70326cb5be9dffa05e25799a9f7e70bf705b26))

### Documentacao

* **repo:** corrige links relativos na documentacao ([696debc](https://github.com/victorh-silveira/aether-quantum-engine/commit/696debcf7d191d68d8bdb9b5a89ba4f0fc0faf04))
* **repo:** flexibilizar diretrizes de decisao, filtros e dimensionamento de risco ([34015cb](https://github.com/victorh-silveira/aether-quantum-engine/commit/34015cb99e78456e016f2d941201e3730bea7ad7))

## [6.9.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.9.0...v6.9.1) (2026-12-09)

### Correcoes de Bug

* **scripts:** protege diretorio .git durante limpeza de workspace ([60ad187](https://github.com/victorh-silveira/aether-quantum-engine/commit/60ad187f5642d059b22c5c574f104a4533054722))

## [6.9.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.8.2...v6.9.0) (2026-12-09)

### Funcionalidades

* **llm:** desambigua continuacao ativa e rejeicao na narrativa ([4de6e34](https://github.com/victorh-silveira/aether-quantum-engine/commit/4de6e34ba4309b8c07a87de52b70ffbdb100627a))

## [6.8.2](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.8.1...v6.8.2) (2026-12-09)

### Correcoes de Bug

* **repo:** alinhar harness e gates de qualidade ([c5fe46d](https://github.com/victorh-silveira/aether-quantum-engine/commit/c5fe46d2ff7a8dc75cc5df104f6900e0fdaf2707))
* **repo:** isolar parser YAML no gate que o utiliza ([1ae0223](https://github.com/victorh-silveira/aether-quantum-engine/commit/1ae0223d85dae5e38de0e9f19a26f2838e3270f2))
* **repo:** validar o título do PR antes da integração ([0ea0084](https://github.com/victorh-silveira/aether-quantum-engine/commit/0ea00844ab6a796f579d341fea980e6c506ebe28))
* **repo:** validar o título do PR antes da integração ([420647f](https://github.com/victorh-silveira/aether-quantum-engine/commit/420647fe628312ef925b6ee57488937583a23dd2))

## [6.8.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.8.0...v6.8.1) (2026-12-08)

### Correcoes de Bug

* **infra:** preservar falha ao resolver perfis do Compose ([f7aab9e](https://github.com/victorh-silveira/aether-quantum-engine/commit/f7aab9e2a7b24f41dfe44d7906837763db94c08e))
* **orchestrator:** conciliar contratos pendentes e alinhar o harness ([b3aab31](https://github.com/victorh-silveira/aether-quantum-engine/commit/b3aab31348f8a161b4389010d209fd81211a55db))

## [6.8.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.7.3...v6.8.0) (2026-12-08)

### Funcionalidades

* **tools:** medir o efeito isolado do Keltner em sombra ([ce2d17a](https://github.com/victorh-silveira/aether-quantum-engine/commit/ce2d17acd730e4458fab4cec1d54272c93f8de1f))

## [6.7.3](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.7.2...v6.7.3) (2026-12-08)

### Correcoes de Bug

* **engine:** recotar Kelly seletivo com uma ultima stake conservadora ([b584043](https://github.com/victorh-silveira/aether-quantum-engine/commit/b5840439349f2c3613c56aca87fb83042e34230e))

## [6.7.2](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.7.1...v6.7.2) (2026-12-08)

### Correcoes de Bug

* **engine:** corrigir o contexto da previsao direcional M5 do Laya ([de612e6](https://github.com/victorh-silveira/aether-quantum-engine/commit/de612e6c1e91fa6cf59ca6754179f162d4f52e20))

## [6.7.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.7.0...v6.7.1) (2026-12-07)

### Correcoes de Bug

* **engine:** distinguir vetos economicos e validar a frequencia do Laya ([1b34951](https://github.com/victorh-silveira/aether-quantum-engine/commit/1b349515bedb09eb6b50d92ce9d748a463eaf371))

## [6.7.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.6.0...v6.7.0) (2026-12-07)

### Funcionalidades

* **tools:** medir sinais do Laya em sombra com cotacoes demo ([452aa0d](https://github.com/victorh-silveira/aether-quantum-engine/commit/452aa0d4c946f2275b61a4a8ad1e4e7884ccefe8))

### Correcoes de Bug

* **engine:** preservar a rubrica do Laya e validar o desempenho em replay ([536dbaa](https://github.com/victorh-silveira/aether-quantum-engine/commit/536dbaa7e1d7c7b4e6b7ab909c847b9fc0b88568))
* **tools:** alinhar o contrato em sombra ao recebimento da cotacao ([3ac2729](https://github.com/victorh-silveira/aether-quantum-engine/commit/3ac27290d24497a528430c38d43e974578defc42))

### Documentacao

* **engine:** registrar resultados da comparacao pareada das rubricas ([06443d9](https://github.com/victorh-silveira/aether-quantum-engine/commit/06443d96bb4d76d944d414257ed4dec09b8acc12))

## [6.6.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.5.2...v6.6.0) (2026-12-07)

### Funcionalidades

* **engine:** aprimorar contexto laya microestrutura M5 e guardrails anti-exaustao ([a1ea5c4](https://github.com/victorh-silveira/aether-quantum-engine/commit/a1ea5c49b7e9d131deb97e787c6894b2127182c1))

## [6.5.2](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.5.1...v6.5.2) (2026-12-07)

### Correcoes de Bug

* **config:** ajustar skip_policy para liberar continuacoes em tendencia ([2652442](https://github.com/victorh-silveira/aether-quantum-engine/commit/26524423efbc3fda7ce1e53096b415698695a622))

## [6.5.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.5.0...v6.5.1) (2026-12-07)

### Correcoes de Bug

* **orchestrator:** alinhar rotulos do logger aos periodos M5 do SSOT ([94ba64d](https://github.com/victorh-silveira/aether-quantum-engine/commit/94ba64d2b787536f2dd15291959ccd3bb36f7033))

## [6.5.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.4.0...v6.5.0) (2026-12-07)

### Funcionalidades

* **engine:** recalibrar indicadores M5, simetria laya e skip_policy ([e6c8488](https://github.com/victorh-silveira/aether-quantum-engine/commit/e6c8488d16132c983eb1af1ea167471dfdbb1583))

### Documentacao

* **repo:** sincronizar regras e docs para indicadores M5 e skip_policy ([d6ab216](https://github.com/victorh-silveira/aether-quantum-engine/commit/d6ab21678f7c5798759fafcdabaf0f6e979a8b02))

## [6.4.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.3.3...v6.4.0) (2026-12-07)

### Funcionalidades

* **engine:** enriquecer narrativa laya e endurecer guardrails skip_policy ([17a4f9f](https://github.com/victorh-silveira/aether-quantum-engine/commit/17a4f9fd611b55d5c25996e76dd8f32f1f601eb6))

## [6.3.3](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.3.2...v6.3.3) (2026-12-07)

### Correcoes de Bug

* **infra:** atualizar perfis docker, qa, sanitize e check_prometheus ([8bf0aa6](https://github.com/victorh-silveira/aether-quantum-engine/commit/8bf0aa6577a90c4c532d88176ec80f603da39823))

### Refatoracoes Tecnicas

* **app:** atualizar docstrings do orquestrador para M5 e Laya ([51b9446](https://github.com/victorh-silveira/aether-quantum-engine/commit/51b9446935c50615137fff1692e35c4aeb604f34))
* **scripts:** remover alvo legado e atualizar docker-restart no makefile ([ca2065c](https://github.com/victorh-silveira/aether-quantum-engine/commit/ca2065cc0914ea5eee21a7dab4d407fe22b7f2f9))

### Documentacao

* **repo:** atualizar documentacao tecnica e templates para v6.x ([df282e4](https://github.com/victorh-silveira/aether-quantum-engine/commit/df282e48b59b74a7e0d7de4341de8ee23ea480ba))

## [6.3.2](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.3.1...v6.3.2) (2026-12-07)

### Correcoes de Bug

* **scripts:** tornar make docker-logs continuo por padrao ([c6b6996](https://github.com/victorh-silveira/aether-quantum-engine/commit/c6b6996bf7ac8f326ce1c6d7223724f2e4a2b4d6))

## [6.3.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.3.0...v6.3.1) (2026-12-07)

### Correcoes de Bug

* **infra:** ajustar tipografia de gauge e cards stat nos dashboards grafana ([1d0281d](https://github.com/victorh-silveira/aether-quantum-engine/commit/1d0281d93593dbfa5f2eef965db75f83401f1f16))

## [6.3.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.2.0...v6.3.0) (2026-12-07)

### Funcionalidades

* **domain:** ativar filtro de doji, zscore extremo e slippage 0.08 atr ([9e622d9](https://github.com/victorh-silveira/aether-quantum-engine/commit/9e622d9f48d51c7c84d47fd8e1375e65617d4cf7))
* **engine:** adicionar warmup cuda no startup e normalizar labels prometheus ([863261f](https://github.com/victorh-silveira/aether-quantum-engine/commit/863261f445b80fe7d205edcf458735f192cb8c61))

## [6.2.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.1.1...v6.2.0) (2026-12-07)

### Funcionalidades

* **infra:** correlacionar prometheus, tempo e dashboards no grafana ([1bf9f8a](https://github.com/victorh-silveira/aether-quantum-engine/commit/1bf9f8a057a101a970b9b337114cc1315e2b9eed))
* **infra:** unificar trace_id otel e expor exemplars openmetrics ([566ecf4](https://github.com/victorh-silveira/aether-quantum-engine/commit/566ecf4c82e6efb375d5fa5f64949a8dfea01a4a))

### Documentacao

* **repo:** adicionar indice em infra para evitar truncamento no github ([8dc05f9](https://github.com/victorh-silveira/aether-quantum-engine/commit/8dc05f9e67d976da8b529e4e11f89561e6e03ed3))

## [6.1.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.1.0...v6.1.1) (2026-12-07)

### Correcoes de Bug

* **infra:** ajustar ui/ux, last_over_time e tempo nos dashboards grafana ([969e022](https://github.com/victorh-silveira/aether-quantum-engine/commit/969e022b32932004cf1cee7cd143ee44d0bb0673))
* **orchestrator:** aguardar scrape final do prometheus no shutdown ([424cb32](https://github.com/victorh-silveira/aether-quantum-engine/commit/424cb3238f411e6b095987bc4b58b06990be176f))

## [6.1.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v6.0.0...v6.1.0) (2026-12-07)

### Funcionalidades

* **domain:** refinar filtros de assertividade e risco no laya ([fabfc14](https://github.com/victorh-silveira/aether-quantum-engine/commit/fabfc143a32b9ec58c0d44be48ebeb721c128db3))
* **infra:** implementar observabilidade opentelemetry e telemetria sre ([870a668](https://github.com/victorh-silveira/aether-quantum-engine/commit/870a668b6859c9e112191432fe22d08da69a2cf8))

### Correcoes de Bug

* **infra:** corrigir provisionamento grafana e grid ui/ux dos dashboards ([3f84c17](https://github.com/victorh-silveira/aether-quantum-engine/commit/3f84c17a223ce7ef50dad410011e276be014b316))

### Refatoracoes Tecnicas

* **infra:** elevar containers docker, dashboards grafana e sql timescaledb ([0289e0b](https://github.com/victorh-silveira/aether-quantum-engine/commit/0289e0b35b12e33f003d3eca49b1520889fdbc19))

### Documentacao

* **repo:** elevar readme e metadados do projeto para nivel senior [skip ci] ([9628616](https://github.com/victorh-silveira/aether-quantum-engine/commit/9628616a720d2dfa880fcdf777e9959556b3e667))
* **repo:** remover versoes obsoletas do changelog [skip ci] ([263fc6e](https://github.com/victorh-silveira/aether-quantum-engine/commit/263fc6eb203404c48cc61caced6fdefac4f1663e))
* **repo:** sincronizar documentacao, agentes, regras e skills em nivel senior [skip ci] ([5a185ee](https://github.com/victorh-silveira/aether-quantum-engine/commit/5a185eeb62c12bea60e120537ff8aa3be1c12cc8))

## [6.0.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.13.0...v6.0.0) (2026-12-06)

### ⚠ BREAKING CHANGES

* **all:** substitui integralmente a estrategia M15 anterior pelo
motor continuo Laya System 1 no R_10 M5 e inaugura a versao 6.0.0.

### Funcionalidades

* **all:** adicione adaptador tabular, log de entrada e filtro de contratos reais ([e5ca496](https://github.com/victorh-silveira/aether-quantum-engine/commit/e5ca496b54c9c556702e62c05529adb08b5a9e55))
* **all:** adicione canal duplo, guarda de compra e auditoria de ciclo ([794cb89](https://github.com/victorh-silveira/aether-quantum-engine/commit/794cb8939cb15c1a92892fb49b920a6b4cb79c68))
* **all:** adicione evolucao de calibracao, adaptacao de pesos, risco e telemetria ([103ee93](https://github.com/victorh-silveira/aether-quantum-engine/commit/103ee938ca777142a09f06e2677197a7b5708a4c))
* **all:** consolidar motor continuo laya system 1 no r10 m5 ([fda0d35](https://github.com/victorh-silveira/aether-quantum-engine/commit/fda0d35fad81297bb65af46f39ad11a7a6ced674))
* **all:** migre risco para modo seletivo e adicione varredura de sinteticos ([9064ec0](https://github.com/victorh-silveira/aether-quantum-engine/commit/9064ec0b14586ebd8aa94d556c5e68ad5f183b90))
* **engine:** adicione guardas senior de execucao e telemetria de sessao ([0660ec1](https://github.com/victorh-silveira/aether-quantum-engine/commit/0660ec122a81dd2a80b10371a3509faa4f7a19cd))
* **engine:** aprimore inferencia laya, risco kelly, ddd e documentacao ([46d5968](https://github.com/victorh-silveira/aether-quantum-engine/commit/46d5968a33a8e7636b640b74b43231fd6c0319df))
* **engine:** habilite cuda e integre fluxo laya ao makefile ([e80ed7e](https://github.com/victorh-silveira/aether-quantum-engine/commit/e80ed7ef744e07870eff35833f0ae754fbfff6fc))
* **engine:** integre kelly e prepare treinamento temporal do laya ([61edc1c](https://github.com/victorh-silveira/aether-quantum-engine/commit/61edc1c127dca210e405a2ed68c6f21fef9e8f3d))
* **engine:** refatorar motor continuo R_10 M5 com decisao 100% Laya System 1 ([adcaf8a](https://github.com/victorh-silveira/aether-quantum-engine/commit/adcaf8ac1679005b2c02fb88e49ee0eddce6bd1d))
* **tools:** adicione fase 1 ml com simetria, gate ev, bf16 e benchmark ([1e61dc3](https://github.com/victorh-silveira/aether-quantum-engine/commit/1e61dc35496137bc556a54297bf16315f0a99f52))
* **tools:** melhore paginacao historica e adicione auditoria de retorno ao vivo ([6178e1e](https://github.com/victorh-silveira/aether-quantum-engine/commit/6178e1e650b829a766b0c8c91ae755a49904151f))

### Correcoes de Bug

* **all:** ativar modo seletivo e protecao contra derrapagem adversa ([5a5c166](https://github.com/victorh-silveira/aether-quantum-engine/commit/5a5c1663595cca3500ee870eba5a1b16b69c6846))
* **all:** corrija telemetria, deriva de liquidacao, configuracao e distintivos ([1399bbd](https://github.com/victorh-silveira/aether-quantum-engine/commit/1399bbd6ebb2376ffade5d6d0a7e22dbb2bd35b3))
* **config:** desativar recuperacao por payout e alinhar filtros do R_10 ([c77b262](https://github.com/victorh-silveira/aether-quantum-engine/commit/c77b2623947369edb31ba3913a26a31075fa174f))
* **engine:** corrija dados M5 e contexto completo do laya ([7048ed9](https://github.com/victorh-silveira/aether-quantum-engine/commit/7048ed9b8c3916e6d3bb14cd1efb4fc79f8110f7))
* **orchestrator:** alinha expiracao M5, compacta contexto e reativa recuperacao ([caac337](https://github.com/victorh-silveira/aether-quantum-engine/commit/caac3379e9ffe5bf353cfd4af3d62a1d4575d324))
* **orchestrator:** otimiza monitoramento de liquidacao, isola rastreamento e registra entrada ([7125e19](https://github.com/victorh-silveira/aether-quantum-engine/commit/7125e1904cbdef50f06319b13ff0fc0cac02d5c6))
* **orchestrator:** reconcilia intencao de compra pendente apos queda de conexao ([de31cab](https://github.com/victorh-silveira/aether-quantum-engine/commit/de31cabb4f1e2ee2f76655b743ec4599efbc6798))
* **orchestrator:** trata tempo esgotado na reconexao, isola rastreamento e antecipa entrada ([a24efaa](https://github.com/victorh-silveira/aether-quantum-engine/commit/a24efaa35c28bc00076defe77e4ebd9594e57cc4))
* **pres:** padronize logs numericos com duas casas decimais ([760cc43](https://github.com/victorh-silveira/aether-quantum-engine/commit/760cc43d82c1518fd9653b1a73c176a63b0f52d5))
* **test:** remover dependencia scipy no replay e cobrir ramo windows ([a05813b](https://github.com/victorh-silveira/aether-quantum-engine/commit/a05813bfb3d651f4547c86d6b7ea1b18686d133c))

### Refatoracoes Tecnicas

* **all:** remover ajuste fino local e operar apenas com o modelo base ([32d879b](https://github.com/victorh-silveira/aether-quantum-engine/commit/32d879bed4ec6017d6b4363b490ba521c6aaf82e))

### Documentacao

* **repo:** atualizar descricao do projeto para laya system 1 no r10 m5 ([4d8599e](https://github.com/victorh-silveira/aether-quantum-engine/commit/4d8599ec7103a0419288a07da4a3f3614b28342e))
* **repo:** organize ajuda do make com descricoes objetivas ([087b6ee](https://github.com/victorh-silveira/aether-quantum-engine/commit/087b6eef45e73335a094f742df46d0df27fe9c34))
