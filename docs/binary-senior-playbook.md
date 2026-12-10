# Playbook de Execucao Senior: Opcoes Binarias Rise/Fall M5 (`R_10`)

## 1. Principios Operacionais

1. **Motor de Decisao:** A direcao binaria (`CALL`/`PUT`) e conduzida pelo motor **Laya System 1** (`convaiinnovations/laya` por padrao), alimentado por velas **M5 fechadas (`300s`)**, pacote completo de indicadores causais e narrativa tecnica em 3 estados, com suporte a ajustes de rubrica, calibracao, fine-tuning ou checkpoints conforme o SSOT.
2. **Ativo Unico:** `R_10` (Volatility 10 Index — operacao 24/7 na Deriv).
3. **Seletividade & Protecao de Execucao:** Antes de enviar qualquer ordem, `laya.skip_policy`, `kelly_selective` e `SPOT_SLIP_VETO` aplicam os filtros e limites configurados no SSOT contra entradas fora de politica ou derrapagem adversa.

---

## 2. Checklist de Execucao do Ciclo M5

1. **Janela Temporal (`max_entry_delay_seconds: 15`):** rejeita entradas atrasadas apos o fechamento da vela M5 (`atraso_vela`).
2. **Faixa de Probabilidade (`min_probability: 0.50`, `max_probability: 0.695`):** configuracao padrao que desativa o piso direcional e mantem o teto de score (`climax_probabilidade`), ajustavel via SSOT. O Kelly avalia o ponto de equilibrio pelo payout cotado. A politica estrutural padrao segue com `block_counter_momentum: false`, `bb_extreme_margin: 0.08` (`bb_extreme_requires_counter_candle: true`) e guardrails anti-exaustao (`max_keltner_pct_b: 1.12`, `low_hurst_threshold: 0.50`, `max_low_hurst_body_atr: 0.80`, `max_macro_opposed_streak: 3`).
3. **Viabilidade Economica (`min_payout_rate: 0.75`):** valida payout liquido minimo na cotacao preliminar e final (`payout_baixo`), evitando degradacao de break-even.
4. **Guarda de Derrapagem (`max_adverse_spot_slippage_atr: 0.18`):** `SPOT_SLIP_VETO` aborta a compra se o `spot` da proposta ja se deslocou contra a direcao acima do limite configurado em relacao ao `close_t`.
5. **Reconciliacao Ativa (`PurchaseIntent`):** em queda de socket ou timeout de compra, reconcilia o contrato diretamente via `portfolio` e `profit_table` antes de liberar o ciclo seguinte.

---

## 3. Gestao de Capital (`kelly_selective`) e Stop-Win

- **Kelly Fracionado Seletivo:** `fraction: 0.15`, `max_base_pct: 0.02` (`2.00%` maximo por entrada base), `floor_enabled: false` e `recovery.enabled: true` (`payout_amortization`) como padrao no SSOT (ajustaveis conforme estrategia), respeitando o teto absoluto inviolavel de **`5.00%`**.
- **Stop-Win Realizado:** `stop_win_pct: 0.02` (`2.00%`), disparado exclusivamente pelo lucro realizado da sessao (`realized_session_pnl`), com saldo sincronizado via `balance_after` real e telemetria `SESSION_STATS | W=... L=... WR=...% | PnL=... | meta=...% | pending=...` a cada liquidacao.

No Kelly seletivo com edge positivo, `risk_management.kelly.base_pct: 0.005` determina a primeira ordem da sessao sobre o saldo disponivel, arredondado para cima ao centavo. Apos a primeira liquidacao, a stake e o maior valor entre essa base e o Kelly fracionado, limitada pelo teto base configurado (`1,25%` por padrao) e pelo teto absoluto de `5%`.
