# Fase 10 — Demo Controlada e Plano de Interrupção (`R_10` M1)

- **Status:** `BLOQUEADA_ATE_APROVACAO_FASE_9`
- **Portão automatizado:** `src/application/services/orchestrator/controlled_demo_preflight.py`

## 1. Pré-Condições Obrigatórias (Pré-Voo)

A execução da demo controlada só pode ser iniciada após **aprovação manual explícita da Fase 9** (28 dias prospectivos reais) e validação de todos os itens abaixo por `validate_controlled_demo_preflight`:

1. Conta exclusivamente `demo` (`account_mode = "demo"`).
2. Dimensionamento `fixed_min` (stake mínima fixa), com `Recovery` desligado, `Paroli` desligado e `Kelly` sem alterar a stake.
3. Kill-switch testado antes da sessão (bloqueando novas compras sem bloquear reconciliação).
4. Artefato congelado e hash SHA-256/digest verificado contra o pré-registro.
5. Limites de sessão e dia ativos (`2%` / `40` operações em `America/Sao_Paulo`, `3` perdas consecutivas + cooldown `300s`).
6. Este plano de interrupção presente e revisado.

## 2. Plano de Interrupção Imediata (`should_halt_controlled_demo`)

Ao atingir **qualquer** uma das condições abaixo, o motor **encerra/pausa imediatamente novas entradas** mantendo apenas a reconciliação de contratos abertos:

- Stop-loss de sessão (`stop_loss`) ou limite diário (`limite_diario`);
- Drawdown máximo (`drawdown_maximo`) ou limite de operações (`limite_operacoes`);
- Cooldown ativo (`cooldown_ativo`) ou kill-switch (`kill_switch_ativo`);
- Falha de dados (`falha_dados`), falha de artefato (`falha_artefato`) ou falha de reconciliação (`falha_reconciliacao`).

## 3. Comparação Pareada e Relatório Final

Cada ciclo da demo controlada deve registrar e comparar:

- Decisão da sombra unificada vs decisão demo;
- Cotação, idade da cotação, envio da compra, derrapagem observada;
- Liquidação oficial da corretora, PnL oficial e reconciliação de 100%.

**Regra de governança:** qualquer aumento de stake ou discussão sobre conta real é proibido antes da aprovação formal do relatório final da Fase 10.
