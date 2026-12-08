---
name: aether-session-review
description: "Revisao de sessoes de trading, auditoria de logs, dimensionamento kelly_selective, payouts e conciliacao TimescaleDB."
---

# Skill: Revisao de Sessoes de Trading e Auditoria

Procedimento operacional padrao para auditoria forense de sessoes do **Aether Quantum Engine** (`R_10` M5 — **Laya System 1**), validacao do dimensionamento `kelly_selective`, inspecao de vetos tecnicos/economicos e conciliacao financeira entre Deriv API, Redis e TimescaleDB.

---

## 1. Contexto e Pre-requisitos

Antes de iniciar qualquer revisao de sessao ou auditoria de desempenho, consultar obrigatoriamente:

- **Documentacao Canonica:** `docs/strategy-laya.md`, `docs/validacao-rubrica-laya.md`, `docs/engineering-settlement.md` e `docs/engineering-observability.md`.
- **Regras Vinculadas:** `.agents/rules/aether-risk-sizing.mdc`, `.agents/rules/aether-laya-decision.mdc`, `.agents/rules/aether-orchestrator-infra.mdc` e `.agents/rules/aether-observability-telemetry.mdc`.

---

## 2. Procedimento Operacional Passo a Passo

### Etapa 1 — Correlacao e Integridade de Contexto (`logs/engine.log` + Tempo)
1. **Rastreamento por `trace_id`:** Correlacionar cada ciclo M5 entre `logs/engine.log` (`[cN|R_10|t=...]`), os spans `aether.trading_cycle` no Tempo (`:4318`), os exemplars no Prometheus (`:9100/metrics`) e os registros em `contract_executions.trace_id`.
2. **Auditoria de `LAYA_CONTEXT`:** Verificar obrigatoriamente a assinatura do estado (`sig`), o identificador/versao da rubrica (`rubric`), o `epoch` da ultima vela M5 fechada e `dropped=0` antes de comparar probabilidades ou resultados entre sessoes.
3. **Integridade de Execucao e Conexao:** Inspecionar `logs/engine*.log` buscando quedas de socket Deriv WSS, timeouts de cotacao, reconciliacoes via `PurchaseIntent` (`portfolio` / `profit_table`), vetos de derrapagem (`SPOT_SLIP_VETO` > `0.18 ATR`) e filtros de exaustao (`laya.skip_policy`).

### Etapa 2 — Auditoria de Dimensionamento (`kelly_selective`) e Vetos Economicos
Validar cada ciclo e ordem executada contra os parametros do SSOT (`config/settings.json`):

| Regra / Contrato | Parametro SSOT e Comportamento Esperado |
| :--- | :--- |
| **Modo Operacional** | `kelly_selective` com `floor_enabled: false` e `recovery.enabled: false` (proibida qualquer recuperacao geometrica ou Martingale). |
| **Primeira Ordem (`edge > 0`)** | Utiliza `risk_management.kelly.base_pct: 0.005` (`0.50%` sobre o saldo disponivel, arredondado para cima ao centavo), registrada com `KELLY source=BASE`. |
| **Escala Pos-Liquidacao** | Apos a primeira liquidacao, `stake = min(max(base_pct, kelly_fracionado), max_base_pct, 0.05)`, com `fraction = 0.05`, `max_base_pct = 0.0125` (`1.25%`) e teto absoluto de `5.00%` da banca. |
| **Payout e Edge** | `min_payout_rate = 0.75`. Ciclos com `edge <= 0` ou payout abaixo do minimo retornam `SKIP` sem envio de ordem. |
| **Separacao de Vetos (`SKIP`)** | Ciclos vetados antes da cotacao registram stake zero. Vetos economicos pos-cotacao distinguem `sem_edge_kelly` de `stake_kelly_inviavel`, registrando `payout` liquido, `equilibrio` e `edge`. |
| **Recotacao Conservadora** | Quando houver convergencia na quarta tentativa conservadora, conferir o evento `KELLY_RECOTACAO` (quarta tentativa, stake efetiva e alvo calculado, sem tolerancia acima do Kelly recalculado). |
| **Stop-Win Realizado** | Confirmar encerramento gracioso da sessao ao atingir `stop_win_pct = 0.02` (`2.00%`), calculado exclusivamente sobre `realized_session_pnl`. |

### Etapa 3 — Conciliacao Financeira e Estatistica (Deriv vs. Redis vs. TimescaleDB)
1. **Reconciliacao de Contratos:** Cruzar os contratos liquidados na `profit_table` e `portfolio` da Deriv com a fila de settlement Redis ZSET e a tabela `contract_executions` no TimescaleDB, garantindo idempotencia (zero duplicidade de `contract_id`).
2. **Separacao M5 vs. Ticks:** Separar o diagnostico direcional entre fechamentos M5 (`ohlc_bars`) da liquidacao real por ticks na Deriv.
3. **Metricas Estatisticas da Sessao:** Auditar Win Rate real, Brier Score, ECE, EV observado e PnL realizado contra as metricas expostas em `:9100/metrics` (`brier`, `ece`, `wr_zscore`, `drift_alert`).

---

## 3. Ferramentas e Comandos de Verificacao

Executar no ambiente **WSL Linux (Bash)** com o ambiente Conda `deriv-api` ativo:

| Ferramenta / Comando | Finalidade na Auditoria |
| :--- | :--- |
| `python -m tools.check_prometheus` | Valida series ativas, drift e precisao integral em `http://127.0.0.1:9100/metrics`. |
| `python -m tools.laya_shadow_report` | Gera relatorio da validacao prospectiva em sombra, incluindo sinais vetados (`SKIP`) e o primeiro contraimpulso. |
| `python -m tools.laya_direction_replay` | Executa replay direcional pareado nas velas M5 fechadas medindo `CALL`, `PUT`, inversoes e Brier Score. |
| `python -m tools.laya_inference_probe` | Valida determinismo de inferencia offline sobre o modelo base `convaiinnovations/laya` sem executor de ordens. |

---

## 4. Criterios de Aceite (Definition of Done)

Nenhuma revisao de sessao pode ser concluida sem confirmar:

1. **Conciliacao Integral:** Saldo inicial, stakes aplicadas, payouts recebidos e `realized_session_pnl` estritamente consistentes entre `logs/engine.log`, `profit_table` da Deriv, Redis ZSET e `contract_executions` (TimescaleDB).
2. **Conformidade de Risco:** Zero ordens acima de `max_base_pct` (`1.25%`) ou do teto absoluto (`5.00%`), `KELLY source=BASE` validado na primeira entrada elegivel e zero entradas com `edge <= 0` ou recuperacao geometrica.
3. **Rastreabilidade:** Todos os ciclos auditados correlacionados por `trace_id`, com `LAYA_CONTEXT` (`sig`, `rubric`, `epoch`, `dropped=0`) e vetos economicos (`sem_edge_kelly` vs. `stake_kelly_inviavel`) devidamente registrados.
4. **Higiene e Sincronizacao:** Relatorios e eventuais atualizacoes em `.md`/`.mdc` escritos em PT-BR, sem emojis e alinhados ao `aether-surface-sync`.