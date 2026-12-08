# Playbook de Execucao Senior: Opcoes Binarias Rise/Fall M5 (`R_10`)

## 1. Principios Operacionais

1. **Autoridade de Decisao:** **100% da direcao binaria (`CALL`/`PUT`)** pertence ao modelo base **Laya System 1** (`convaiinnovations/laya`, `vegaml=False`), alimentado por velas **M5 fechadas (`300s`)**, pacote completo de indicadores causais e narrativa tecnica em 3 estados.
2. **Ativo Unico:** `R_10` (Volatility 10 Index — operacao 24/7 na Deriv).
3. **Seletividade & Protecao de Execucao:** Antes de enviar qualquer ordem, `laya.skip_policy`, `kelly_selective` e `SPOT_SLIP_VETO` filtram entradas sem vantagem matematica ou com derrapagem adversa, sem alterar probabilidades do Laya.

---

## 2. Checklist de Execucao do Ciclo M5

1. **Janela Temporal (`max_entry_delay_seconds: 15`):** rejeita entradas atrasadas apos o fechamento da vela M5 (`atraso_vela`).
2. **Faixa de Probabilidade (`min_probability: 0.50`, `max_probability: 0.695`):** desativa o piso direcional e mantém o teto de score (`climax_probabilidade`). O Kelly avalia o ponto de equilíbrio pelo payout cotado. A política estrutural segue com `block_counter_momentum: false`, `bb_extreme_margin: 0.08` (`bb_extreme_requires_counter_candle: true`) e guardrails anti-exaustao (`max_keltner_pct_b: 1.12`, `low_hurst_threshold: 0.50`, `max_low_hurst_body_atr: 0.80`, `max_macro_opposed_streak: 3`).
3. **Viabilidade Economica (`min_payout_rate: 0.75`):** valida payout liquido minimo na cotacao preliminar e final (`payout_baixo`), evitando degradacao de break-even.
4. **Guarda de Derrapagem (`max_adverse_spot_slippage_atr: 0.18`):** `SPOT_SLIP_VETO` aborta a compra se o `spot` da proposta ja se deslocou contra a direcao acima de `0.18 ATR` em relacao ao `close_t`.
5. **Reconciliacao Ativa (`PurchaseIntent`):** em queda de socket ou timeout de compra, reconcilia o contrato diretamente via `portfolio` e `profit_table` antes de liberar o ciclo seguinte.

---

## 3. Gestao de Capital (`kelly_selective`) e Stop-Win

- **Kelly Fracionado Seletivo:** `fraction: 0.05`, `max_base_pct: 0.0125` (`1.25%` maximo por entrada base), `floor_enabled: false` e `recovery.enabled: false`, operando apenas com `edge > 0` ate o teto absoluto de **`5.00%`**.
- **Stop-Win Realizado:** `stop_win_pct: 0.02` (`2.00%`), disparado exclusivamente pelo lucro realizado da sessao (`realized_session_pnl`), com saldo sincronizado via `balance_after` real e telemetria `SESSION_STATS | W=... L=... WR=...% | PnL=... | meta=...% | pending=...` a cada liquidacao.

No Kelly seletivo com edge positivo, `risk_management.kelly.base_pct: 0.005` determina a primeira ordem da sessão sobre o saldo disponível, arredondado para cima ao centavo. Após a primeira liquidação, a stake é o maior valor entre essa base e o Kelly fracionado, limitada pelo teto de 1,25% da banca e pelo teto absoluto de 5%.
