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

## [5.13.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.12.0...v5.13.0) (2026-11-25)

### Funcionalidades

* **scripts:** adicione pesquisa causal de frequencia M15 ([192bb2d](https://github.com/victorh-silveira/aether-quantum-engine/commit/192bb2d45b4fb0e82ec9ba45cbccd05d3a6c1fd7))

## [5.12.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.11.0...v5.12.0) (2026-11-25)

### Funcionalidades

* **engine:** migrar estrategia para persistent_trend_v3 e cluster risk budget ([fe2e458](https://github.com/victorh-silveira/aether-quantum-engine/commit/fe2e458a47b92ca06e0d895b9dd6be0f1148b151))

## [5.11.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.10.1...v5.11.0) (2026-11-25)

### Funcionalidades

* **engine:** integrar gate de calendario economico e cap de correlacao regional ([a4f8c39](https://github.com/victorh-silveira/aether-quantum-engine/commit/a4f8c392a7572883c842c8af846de406e4179757))

## [5.10.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.10.0...v5.10.1) (2026-11-25)

### Correcoes de Bug

* **engine:** alinhar motivo de sinal do multi_regime_hf ao contrato setup_confirmado ([daf307f](https://github.com/victorh-silveira/aether-quantum-engine/commit/daf307f0c0080aa9fa9d7a8453535f8e31b81805))

## [5.10.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.9.0...v5.10.0) (2026-11-25)

### Funcionalidades

* **engine:** ativar portfolio multi-regime de alta frequencia e porta grafana ([1d35eff](https://github.com/victorh-silveira/aether-quantum-engine/commit/1d35effffb1c33e66123b94bcdb43c59a72f49fe))

## [5.9.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.8.0...v5.9.0) (2026-11-24)

### Funcionalidades

* **engine:** vetar velas sem pavio superior na compressao ([58bf027](https://github.com/victorh-silveira/aether-quantum-engine/commit/58bf02767a94e226bb3c20a30d90e38fbc4faaff))

## [5.8.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.7.1...v5.8.0) (2026-11-24)

### Funcionalidades

* **engine:** expandir frequencia operacional, unificar piso e sincronizar manuais ([e449a8e](https://github.com/victorh-silveira/aether-quantum-engine/commit/e449a8e480e2ec510b7a98c65e4cb26b07fabe24))

## [5.7.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.7.0...v5.7.1) (2026-11-23)

### Correcoes de Bug

* **engine:** alimentar tendencia h1 direta no dual_sniper e alinhar fuso brt ([ac77e51](https://github.com/victorh-silveira/aether-quantum-engine/commit/ac77e515a6bf10c9636f543635d0e0946ef24e2b))

## [5.7.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.6.0...v5.7.0) (2026-11-20)

### Funcionalidades

* **risk:** calibrar meta diaria para 4 porcento e desativar tiro unico ([be18c20](https://github.com/victorh-silveira/aether-quantum-engine/commit/be18c20fe04f08433f09445794bed82cf377e445))

## [5.6.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.5.1...v5.6.0) (2026-11-20)

### Funcionalidades

* **engine:** adicionar variante bimodal dual_sniper m15 e contexto cross-asset ([4bcf145](https://github.com/victorh-silveira/aether-quantum-engine/commit/4bcf14565bb52e8615b47539ddb5a329eb3cc401))

## [5.5.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.5.0...v5.5.1) (2026-11-20)

### Correcoes de Bug

* **engine:** exigir aceleracao macd no setup senior e alinhar telemetria otc ([70f85f6](https://github.com/victorh-silveira/aether-quantum-engine/commit/70f85f6cef318c2b6d33facdc91079834b4cc812))

## [5.5.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.4.0...v5.5.0) (2026-11-20)

### Funcionalidades

* **engine:** remover bloqueio horario de killzone e liberar mercados fechados otc ([e327541](https://github.com/victorh-silveira/aether-quantum-engine/commit/e3275418f66d15658e9b8a863db114482d08d61d))

## [5.4.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.3.2...v5.4.0) (2026-11-19)

### Funcionalidades

* **all:** exigir aceleracao macd no r6, teto 2.30 atr e liberar 12 ativos otc ([5ae8b76](https://github.com/victorh-silveira/aether-quantum-engine/commit/5ae8b76d6fef594db4b572c8e82c846740f8c32e))

## [5.3.2](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.3.1...v5.3.2) (2026-11-19)

### Correcoes de Bug

* **engine:** endurecer filtro doji/macd e calibrar sinais em tendencia m15 ([44dcfa1](https://github.com/victorh-silveira/aether-quantum-engine/commit/44dcfa1d7f732b31ef977d4a29020f6dff2bd100))

## [5.3.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.3.0...v5.3.1) (2026-11-18)

### Correcoes de Bug

* **infra:** fixar runner ubuntu-24.04 no pipeline ci para python 3.13.12 ([ea8cff3](https://github.com/victorh-silveira/aether-quantum-engine/commit/ea8cff323f7566014865095a70aa5c3357988e74))

### Refatoracoes Tecnicas

* **all:** consolidar modulos internos, imutabilidade de risco e imports do indicador ([eca6a6b](https://github.com/victorh-silveira/aether-quantum-engine/commit/eca6a6bda73254cc617b83a3521acc49271ed688))
* **all:** mover modulos da raiz para src e unificar pyproject ([f1e97cb](https://github.com/victorh-silveira/aether-quantum-engine/commit/f1e97cb14446ca790764beb4257e130391b6849a))

## [5.3.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.2.2...v5.3.0) (2026-11-17)

### Funcionalidades

* **all:** adicionar regime adaptativo de tendencia m15 ao setup institucional ([a64dc26](https://github.com/victorh-silveira/aether-quantum-engine/commit/a64dc26214e7324d3471d4ed01f90463c5521492))

## [5.2.2](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.2.1...v5.2.2) (2026-11-16)

### Correcoes de Bug

* **all:** propagar endpoint otlp de telemetria na inicializacao ([fb1114a](https://github.com/victorh-silveira/aether-quantum-engine/commit/fb1114aa9d0319b6987f9ff48905272df55f9c66))

## [5.2.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.2.0...v5.2.1) (2026-11-16)

### Correcoes de Bug

* **all:** corrigir exportacao otlp, auditoria m15 e logs de bloqueio ([776c8c7](https://github.com/victorh-silveira/aether-quantum-engine/commit/776c8c753c49cb5ed49dde410521b4bb394dfd7e))

## [5.2.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.1.1...v5.2.0) (2026-11-13)

### Funcionalidades

* **all:** endurecer filtros institucionais m15 e selecionar ativos otc ([05c70fa](https://github.com/victorh-silveira/aether-quantum-engine/commit/05c70fa4dcad21c4e6371a47b8b1fbaf3a5d99b1))

## [5.1.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.1.0...v5.1.1) (2026-11-13)

### Correcoes de Bug

* **all:** isolar identificador de rastreio por ciclo e corrigir auditoria m15 ([bf9a159](https://github.com/victorh-silveira/aether-quantum-engine/commit/bf9a1594ec9c28f61a5d85573de9bfb2e0ebb44e))

## [5.1.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.0.3...v5.1.0) (2026-11-12)

### Funcionalidades

* **all:** consolidar observabilidade m15, killzone e sync deriv ([11849a5](https://github.com/victorh-silveira/aether-quantum-engine/commit/11849a59e599478d144ebcf888c625da31743c0f))

## [5.0.3](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.0.2...v5.0.3) (2026-11-10)

### Correcoes de Bug

* **engine:** otimizar killzones canonicas e consistencia de ativos ([fa08bb8](https://github.com/victorh-silveira/aether-quantum-engine/commit/fa08bb80ee350379a1b8ff8f7f25d47ec97d054c))

## [5.0.2](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.0.1...v5.0.2) (2026-11-10)

### Correcoes de Bug

* **engine:** blindar killzones canonicas e teto de exaustao ([a9c17f8](https://github.com/victorh-silveira/aether-quantum-engine/commit/a9c17f89e92963b08ed1f27058e5ad15301c4c5f))

## [5.0.1](https://github.com/victorh-silveira/aether-quantum-engine/compare/v5.0.0...v5.0.1) (2026-11-10)

### Correcoes de Bug

* **engine:** vetar divergencia contraria de macd e calibrar ranking ([4de8f05](https://github.com/victorh-silveira/aether-quantum-engine/commit/4de8f05944656463c2f69fd7af49ad510f97314a))

## [5.0.0](https://github.com/victorh-silveira/aether-quantum-engine/compare/v4.40.2...v5.0.0) (2026-11-10)

### ⚠ BREAKING CHANGES

* **engine:** transicao formal de versao maior para 5.0.0 estabelecendo
a maturidade operacional definitiva.

### Funcionalidades

* **engine:** consolidar arquitetura institucional senior e marco 5.0.0 ([8ed4018](https://github.com/victorh-silveira/aether-quantum-engine/commit/8ed401812ebdc19b204bc3b8d22e34343fa5c204))

# Changelog

Todas as alteracoes notaveis do Aether Quantum Engine a partir da versao senior institucional serao documentadas neste arquivo.
