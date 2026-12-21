# Playbook de Execucao Senior: Opcoes Binarias Rise/Fall M1 (`R_10`)

## 1. Principios Operacionais

1. **Motor de Decisao:** A direcao binaria (`CALL`/`PUT`) e conduzida pelo motor **Laya System 1** (`convaiinnovations/laya` por padrao), alimentado por velas **M1 fechadas (`60s`)**, pacote completo de indicadores causais e narrativa tecnica em 3 estados, com suporte a ajustes de rubrica, calibracao, fine-tuning ou checkpoints conforme o SSOT.
2. **Ativo Unico:** `R_10` (Volatility 10 Index — operacao 24/7 na Deriv).
3. **Seletividade & Protecao de Execucao:** Antes de enviar qualquer ordem, `laya.skip_policy`, `kelly_selective` e `SPOT_SLIP_VETO` aplicam os filtros e limites configurados no SSOT contra entradas fora de politica ou derrapagem adversa.

---

## 2. Checklist de Execucao do Ciclo M1

1. **Janela Temporal (`laya.entry_window_seconds: 15`):** rejeita entradas atrasadas apos o fechamento da vela M1 (`atraso_vela`).
2. **Gate demo.** Duas perdas virtuais consecutivas liberam a avaliação de compra quando o escore do lado atinge 51%. A liquidação demo reinicia a sequência configurada.
3. **Viabilidade econômica.** Pré-cotação e proposta final exigem payout líquido positivo e os limites do SSOT. A confirmação também exige EV positivo com o limite inferior calibrado.
4. **Guarda de Derrapagem (`max_adverse_spot_slippage_atr: 0.15`):** `SPOT_SLIP_VETO` aborta a compra se o `spot` da proposta ja se deslocou contra a direcao acima do limite configurado em relacao ao `close_t`.
5. **Reconciliacao Ativa (`PurchaseIntent`):** em queda de socket ou timeout de compra, reconcilia o contrato diretamente via `portfolio` e `profit_table` antes de liberar o ciclo seguinte.

---

## 3. Gestao de Capital (`kelly_selective`) e Stop-Win

- **Política econômica.** Paroli desligado, Recovery `loss_plus_win` no demo operacional e teto de 5% da banca. Os estudos usam manifesto M1 e US$ 1 em conta demo USD via WSS.
- **Stop-Win Realizado:** `stop_win_pct: 0.02` (`2.00%`), disparado exclusivamente pelo lucro realizado da sessao (`realized_session_pnl`), com saldo sincronizado via `balance_after` real e telemetria `SESSION_STATS | W=... L=... WR=...% | PnL=... | meta=...% | pending=...` a cada liquidacao.

O perfil sem manifesto é registrado como `demo-live`. Consulte os estudos formais no [protocolo M1](validacao-rubrica-laya.md).

No perfil `demo-live` M1, `orchestrator.execution.retry_slippage_once` permite uma nova cotação no tick seguinte apenas se o score superar o equilíbrio do payout. O adaptador revalida a conta, o prazo de 15 s, o saldo, o payout, a stake e a derrapagem de 0,15 ATR antes de reservar a intenção. Um tick repetido ou ainda adverso cancela a entrada. A recotação não reenvia compras.

## Reprodução financeira M1

Em `tests/unit/domain/test_rise_fall_replay.py`, nove contratos com três vitórias resultaram em −US$ 1.024,75. Com US$ 55,09 fixos, a estimativa é −US$ 201,22. Com Recovery limitado por ordem e sem stop loss, as nove entradas resultam em −US$ 308,97 e queda máxima de 3,56%. A simulação mantém o payout proporcional e os desfechos dos contratos já comprados. Não há cotações alternativas para afirmar os resultados dos sinais vetados ou lucro futuro.

| Política | Entradas em 170 ciclos | Acerto | Resultado por ciclo | Queda máxima |
| --- | ---: | ---: | ---: | ---: |
| Registrada | 9 | 33,33% | −US$ 6,03 | 10,36% |
| Fixa | 9 | 33,33% | −US$ 1,18 | 2,48% |
| Recovery sem stop loss | 9 | 33,33% | −US$ 1,82 | 3,56% |

As cinco CALL tiveram uma vitória e resultado de −US$ 466,52. As quatro PUT tiveram duas vitórias e resultado de −US$ 558,23. Os nove desfechos permanecem iguais. O novo dimensionamento já reduz a stake do ciclo 48 de US$ 125,68 para US$ 62,84, alterando os saldos seguintes.

Dos 120 vetos, 86 vieram do equilíbrio do payout e 25 do corte de 51%. Houve quatro vetos por derrapagem, dois por espera de spot, dois por fronteira expirada e um por falta de evidência. Dois registros de atraso ocorreram fora das 170 decisões. O gate virtual teve 20 vitórias, 22 perdas e um sinal pendente. A origem do gate anterior à primeira compra é indeterminada no log antigo.
