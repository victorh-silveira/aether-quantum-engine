# ADR-005 — Sombras Legadas (`--shadow-m1` e `ContractPanel`) e Sombra Unificada

- **Status:** Aceito (26/12/2026)
- **Contexto:** O PR 5 integra `UnifiedShadowEngine` e `UnifiedShadowRuntime` diretamente no `Observer` operacional (`src/application/services/orchestrator/contract_observer.py`), avaliando em paralelo `abstain`, `baseline_without_laya`, `model_with_laya` e `laya_raw` (como referencia nao calibrada) nos gates `0/1/2/3` com EV conservador (`min_ev_margin = 0.02`).
- **Decisao:**
  1. **`--shadow-m1` (`run.py` / `m1_shadow.py`)**: marcado como **depreciado** (`SHADOW_M1_DEPRECATED`) e mantido exclusivamente para reproducao de experimentos legados ate a conclusao da paridade prospectiva da Fase 9.
  2. **`ContractPanel` (`contract_panel.py`)**: marcado como **depreciado para novas decisoes** e mantido apenas em paralelo no `Observer` para preservar leitura de coortes antigas em `laya_shadow_samples` enquanto a janela de transicao (28d + 28d) nao e concluida.
  3. **Fonte canonica nova**: `UnifiedShadowRuntime` + `UnifiedShadowStore` (`artifacts/unified_shadow/records.jsonl`) + `generate_unified_shadow_report.py`.
- **Consequencias:** Nenhuma decisao de sombra ou demo trata score bruto do Laya como probabilidade calibrada, e falhas de artefato produzem `ABSTAIN` estruturado sem fallback.
