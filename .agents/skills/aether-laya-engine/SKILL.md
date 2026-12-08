---
name: aether-laya-engine
description: "Execucao, diagnostico e manutencao do motor continuo Laya System 1 no R_10 M5."
---

# Skill: Aether Laya Engine (`R_10` M5 Continuo)

Procedimento operacional padrao para execucao diaria, diagnostico de inferencia, validacao em sombra e manutencao arquitetural do motor **Laya System 1** (`convaiinnovations/laya`) no **Aether Quantum Engine**.

---

## 1. Runbook de Operacao Diaria

O menu `make help` deve permanecer compacto (organizado em **App**, **CI/CD** e **Docker**, contendo apenas comandos essenciais e descricoes objetivas em uma frase, sem metadados ou tutoriais). No ambiente instalado, a rotina diaria segue a sequencia:

| Etapa | Comando / Artefato | Objetivo e Verificacao |
| :--- | :--- | :--- |
| **1. Infraestrutura** | `make docker-up` | Inicializa a stack oficial de 6 containers (`redis`, `timescaledb`, `minio`, `prometheus`, `tempo`, `grafana`). |
| **2. Motor Continuo** | `make app-run` | Executa o orquestrador no host (Conda `deriv-api`, Python 3.13, `laya==0.5.5`, modelo base `convaiinnovations/laya`). |
| **3. Auditoria de Logs** | `logs/engine.log` | Confirmar emissao por ciclo M5 de `LAYA_CONTEXT`, `INDICATORS \| R_10 M5 ...` e `LAYA_DECISION \| R_10 M5 dir=CALL\|PUT ...`. |

---

## 2. Mapa de Arquitetura e Manutencao

Toda intervencao no motor deve respeitar a separacao de camadas DDD/Hexagonal e o limite estrutural de 300 linhas por arquivo:

| Dominio / Camada | Modulo Responsavel | Escopo Tecnico |
| :--- | :--- | :--- |
| **Indicadores Causais** | `src/domain/indicators/technical_indicators.py` | Calculo multiescala alinhado ao SSOT `laya.indicators` em `config/settings.json`. |
| **Modelo de Decisao** | `src/domain/models/laya_decision.py` | Estruturas de dominio, invariantes de decisao e avaliacao da politica de filtros (`skip_policy`). |
| **Risco e Dimensionamento** | `src/domain/risk/kelly_recovery.py` | Logica `kelly_selective` (`floor_enabled: false`, `max_base_pct: 0.0125`, teto absoluto `5%`) e `SPOT_SLIP_VETO` (`0.18 ATR`). |
| **Adapter de Inferencia** | `src/infrastructure/inference/laya_decision_adapter.py` | Integracao isolada com PyTorch/CUDA e modelo base `convaiinnovations/laya` (`vegaml=False`). |
| **Contexto e Tokenizacao** | `src/infrastructure/inference/laya_context.py` | Montagem de estado sem truncamento e validacao integral de tokens da instrucao e opcoes. |
| **Orquestrador M5** | `src/application/services/orchestrator/trading_cycle_entry.py` | Coordenacao do ciclo M5, cotacao, revalidacao de proposta final e envio de ordem. |

---

## 3. Contratos de Contexto, Dados, Risco e Exibicao

- **Integridade de Dados (`StreamHandler`):** `StreamHandler.get_closed_candles(symbol, 300)` exige exclusivamente velas M5 fechadas e contiguas, sem fallback diario, com warmup minimo de **51 barras**.
- **Auditoria de Contexto (`LAYA_CONTEXT`):** Verificar obrigatoriamente `sig`, `rubric` e `dropped=0` no evento `LAYA_CONTEXT`. Os testes com o tokenizer real do checkpoint devem validar os IDs integrais da instrucao e dos dois criterios em ambas as ordens.
- **Progressao de Stake (`kelly_selective`):**
  - A primeira ordem elegivel da sessao (com `edge > 0`) utiliza `risk_management.kelly.base_pct: 0.005`.
  - Apos liquidar a primeira ordem, a stake passa a escalar conforme o Kelly fracionado e o payout cotado, respeitando o teto configurado (`max_base_pct: 0.0125` e teto absoluto de `5%`).
  - Saldo e payout sao revalidados obrigatoriamente na proposta final antes do envio de compra, aplicando `SPOT_SLIP_VETO` (`0.18 ATR`).
- **Formatacao vs. Precisao Interna:** Exibir indicadores, probabilidades, confianca, latencia e valores monetarios com **2 casas decimais** nos logs Python, sem jamais arredondar dados internos de calculo ou metricas Prometheus.

---

## 4. Ferramentas de Validacao, Sombra e Replay

Utilize as ferramentas CLI dedicadas para diagnostico offline e experimentos controlados sem risco de capital:

| Ferramenta | Comando | Finalidade e Regras de Uso |
| :--- | :--- | :--- |
| **Probe Offline** | `python -m tools.laya_inference_probe` | Valida inferencia com pesos locais e sem executor de ordens. Proibido exigir variacao artificial de probabilidades ou prometer rentabilidade. |
| **Validacao em Sombra** | `python -m tools.laya_shadow` | Consulta propostas demo e registra resultados hipoteticos por ticks em tempo real. |
| **Relatorio de Sombra** | `python -m tools.laya_shadow_report` | Consolida desempenho em sombra, incluindo auditoria dos sinais vetados (`SKIP`) e do primeiro contraimpulso. |
| **Keltner Isolado** | `python -m tools.laya_shadow --keltner` | Mede exclusivamente a contribuicao do veto de Keltner, mantendo a rubrica operacional e a mesma cotacao em ambos os cenarios. |
| **Replay Direcional** | `python -m tools.laya_direction_replay` | Compara duas rubricas nas mesmas velas M5, medindo `CALL`, `PUT`, acertos que mudaram e Brier Score sem selecao por score. |

---

## 5. Criterios de Aceite (Definition of Done)

Antes de encerrar qualquer manutencao no motor Laya, confirmar:

1. Nenhum arquivo em `src/` ultrapassa **300 linhas**, com **100% de cobertura** em `make app-test` e `make app-lint` verde.
2. `LAYA_CONTEXT` registra `dropped=0` e tokenizacao validada nas duas ordens sem truncamento.
3. Logs em `logs/engine.log` exibem 2 casas decimais enquanto `:9100/metrics` preserva precisao integral.
4. Arquivos `.md` e `.mdc` impactados atualizados (`aether-surface-sync`) e zero emojis nos artefatos.