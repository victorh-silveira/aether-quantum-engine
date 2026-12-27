# Fase 9 — Pré-Registro da Confirmação Prospectiva (`R_10` M1)

- **Protocolo:** `fase9-confirmacao-prospectiva-v1`
- **Data do pré-registro:** `26/12/2026`
- **Status da coleta:** `DISPENSADA_POR_DECISAO` (27/12/2026 — coleta de 28 dias dispensada por decisão operacional; artefato congelado de 206 amostras manteve `negative_result=true` e `enforce_artifact_for_demo` permanece `false` no SSOT, podendo ser ligado apenas em teste curto)
- **Especificação estruturada:** `config/protocols/fase9_preregistration.json`

## 1. Hipótese e Congelamento

- **Hipótese:** Uma política probabilística calibrada por EV conservador (`min_ev_margin = 0.02`) supera a abstenção e o baseline sem Laya em retorno líquido por ciclo no `R_10` M1 ao longo de 28 dias consecutivos sem ajuste de parâmetros.
- **Políticas pareadas:** `abstain`, `baseline_without_laya`, `model_with_laya`, `laya_raw` (somente referência), sobre os gates virtuais `0, 1, 2, 3`.
- **Versões fixadas:** `schema_version = ds-m1-v1`, `feature_version = fv-m1-v1`, `rubric_version = contract-m1-v1`, `model_revision = ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5`, purga de `75s`.
- **Regra de congelamento:** é proibido realizar tuning, recalibração ou alteração de thresholds durante os 28 dias. Toda lacuna e falha deve ser registrada sem apagar dias desfavoráveis, preservando snapshot e manifesto.

## 2. Critérios de Aprovação, Rejeição e Inconclusão

O avaliador `src/research/reports/prospective_confirmation.py` classifica o resultado exatamente como:

- **`INCONCLUSIVO`** se faltar evidência ou integridade:
  - Dias observados `< 28`, cobertura `< 95%`, entradas da candidata `< 300`, reconciliação `< 100%`, qualquer lacuna crítica não registrada (`> 0`), digest ausente ou nenhuma faixa de calibração com suporte mínimo de `200` observações.
- **`REJEITADO`** se a evidência for íntegra, mas falhar em mérito ou risco:
  - Limite inferior do IC95% de retorno por ciclo `<= 0.0`;
  - Se o Laya for mantido, Brier ou log-loss pior/igual ao baseline sem Laya;
  - Erro de calibração esperado (ECE) `> 0.03` nas faixas com suporte `>= 200`;
  - Drawdown máximo `> 2%` (`0.02`);
  - `p99` de decisão `> 10_000 ms` (`10s`).
- **`APROVADO_PARA_REVISAO_MANUAL`** apenas se todos os critérios acima forem satisfeitos.

## 3. Regra de Promoção

**Promoção automática é estritamente desabilitada (`automatic_promotion: false`).** Qualquer avanço para a Fase 10 (demo controlada) exige revisão humana explícita do relatório final e aprovação manual.
