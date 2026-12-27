# ADR-005 — Sombras Legadas (`--shadow-m1` e `ContractPanel`) e Sombra Unificada

- **Status:** Atualizado e Concluído (27/12/2026)
- **Contexto:** O PR 5 integrou `UnifiedShadowEngine` e `UnifiedShadowRuntime` no `Observer` (`src/application/services/orchestrator/contract_observer.py`), avaliando em paralelo `abstain`, `baseline_without_laya`, `model_with_laya` e `laya_raw` (como referencia nao calibrada) nos gates `0/1/2/3` com EV conservador (`min_ev_margin = 0.02`).
- **Decisao:**
  1. **`--shadow-m1` (`run.py` / `m1_shadow.py`)**: **aposentado e removido** do runtime e CLI em 27/12/2026.
  2. **`ContractPanel` (`contract_panel.py`)**: **aposentado e removido** do `Observer` em 27/12/2026; `Observer` continua persistindo fronteiras e ticks no `ContractArchive` enquanto `UnifiedShadowRuntime` é a fonte canônica de avaliação.
  3. **Fonte canonica unica**: `UnifiedShadowRuntime` + `UnifiedShadowStore` (`artifacts/unified_shadow/records.jsonl`) + `generate_unified_shadow_report.py`.
- **Consequencias:** Nenhuma decisao de sombra ou demo trata score bruto do Laya como probabilidade calibrada, e falhas de artefato produzem `ABSTAIN` estruturado sem fallback.
