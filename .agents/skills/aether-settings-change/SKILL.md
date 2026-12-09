---
name: aether-settings-change
description: "Procedimento formal para alteracao controlada de configuracoes e knobs em config/settings.json (SSOT)."
---

# Skill: Alteracao Controlada de Configuracoes (Settings SSOT)

Procedimento operacional padrao para modificacao, validacao de invariantes e sincronizacao de superficie do arquivo `config/settings.json` (Single Source of Truth) do **Aether Quantum Engine** em ambiente **WSL Linux (Bash)**.

---

## 1. Contexto e Pre-requisitos

Antes de propor ou executar qualquer alteracao em `config/settings.json`, consultar obrigatoriamente:

- **Documentacao Canonica:** `docs/engineering-settings-ssot.md`, `docs/strategy-laya.md` e `docs/binary-senior-playbook.md`.
- **Regras Vinculadas:** `.agents/rules/aether-settings-ssot.mdc`, `.agents/rules/aether-risk-sizing.mdc`, `.agents/rules/aether-laya-decision.mdc` e `.agents/rules/aether-surface-sync.mdc`.
- **Camada de Acesso Tipado:** `src/shared/settings_io.py` (leitura centralizada) e `src/domain/config_knobs.py` (parsers e `dataclasses` imutaveis em runtime).

---

## 2. Hard Gates do SSOT (`config/settings.json`)

Nenhuma alteracao em configuracoes pode ser aprovada se violar:

| Controle | Regra Inviolavel |
| :--- | :--- |
| **Seguranca de Segredos** | Proibido inserir chaves privadas, senhas ou tokens em `config/settings.json` (usar exclusivamente referencias a variaveis de ambiente). |
| **Acesso e Tipagem** | Leitura exclusivamente via `src/shared/settings_io.py` e `dataclasses` tipadas em `src/domain/config_knobs.py` (proibido `open()` direto ou dicionarios soltos). |
| **Fail-Closed Defensivo** | Todo knob deve possuir fallback defensivo e fail-closed. A ausencia de `risk_management.kelly.base_pct` deve preservar a politica legada. |
| **Invariantes de Risco** | Teto absoluto de `5.00%` (`0.05`) por ordem; `kelly_selective` com `floor_enabled: false`, `recovery.enabled: false`, `fraction: 0.05`, `base_pct: 0.005`, `max_base_pct: 0.0125`, `min_payout_rate: 0.75` e `stop_win_pct: 0.02`. |
| **Invariantes Laya (`R_10` M5)** | Modelo base exclusivo `convaiinnovations/laya` (`vegaml: false`), janela M5 de `250` barras (`context_candles: 8`, `max_entry_delay_seconds: 15`) e `max_adverse_spot_slippage_atr: 0.18`. |

---

## 3. Procedimento Operacional Passo a Passo

### Etapa 1 — Planejamento e Hipotese Tecnica
1. **Mapeamento da Chave:** Identificar o caminho exato da chave em `config/settings.json` e o correspondente knob/dataclass em `src/domain/config_knobs.py`.
2. **Hipotese Auditavel:** Documentar a justificativa tecnica da mudanca, vinculando-a as versoes atuais de `rubric` e contexto (`LAYA_CONTEXT`) quando envolver indicadores, `skip_policy` ou dimensionamento.

### Etapa 2 — Edicao e Validacao de Esquema
1. **Atualizacao Tipada:** Editar `config/settings.json` assegurando conformidade estrita de tipos (`int`, `float`, `bool`, `str`), limites defensivos fail-closed e ausencia de segredos.
2. **Ajuste de Knobs (se aplicavel):** Caso um novo knob seja introduzido, implementar sua leitura tipada e valor default defensivo em `src/domain/config_knobs.py` respeitando o teto de **300 linhas** por arquivo e **100%** de docstrings (Interrogate).

### Etapa 3 — Execucao de Testes de Doutrina e Cobertura
1. **Testes de Invariantes (Doutrina):** Executar a suite congelada para garantir que nenhum limite soberano de protecao foi afrouxado.
2. **Lint e Cobertura Integral:** Validar sintaxe JSON, qualidade estatica (`make app-lint`) e cobertura unitaria de **100.00%** em `src/` (`make app-test`).

### Etapa 4 — Sincronizacao Obrigatoria de Superficie (`aether-surface-sync`)
Conforme o mapa de impacto para alteracoes em `config/settings.json` ou knobs, revisar e atualizar todos os artefatos abaixo para refletir os novos valores:
- `AGENTS.md`
- `README.md`
- `docs/engineering-settings-ssot.md`
- `docs/strategy-laya.md`
- `docs/binary-senior-playbook.md`
- `.agents/rules/aether-settings-ssot.mdc`
- `.agents/agents/arquiteto-de-software-senior.md`

---

## 4. Comandos de Verificacao (WSL Bash)

Executar os comandos abaixo utilizando o ambiente Conda `deriv-api`:

| Finalidade | Comando |
| :--- | :--- |
| **Teste de Invariantes SSOT** | `/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe -m pytest -o addopts= tests/unit/application/test_doctrine_settings_ssot.py -v` |
| **Suite Completa de Doutrina** | `/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe -m pytest -o addopts= tests/unit/application/test_doctrine*.py -v` |
| **Lint JSON e Qualidade Estatica** | `make app-lint` |
| **Cobertura Unitaria (`100%`)** | `make app-test` |
| **Matriz de Cobertura de Agentes** | `pytest tests/unit/repo/test_agent_coverage_matrix.py -v` |

---

## 5. Criterios de Aceite (Definition of Done)

Nenhuma alteracao em `config/settings.json` pode ser considerada concluida sem cumprir integralmente:

1. `config/settings.json` validado sintaticamente (JSON lint via `make app-lint`), sem segredos hardcoded e com tipos estritos.
2. Testes de invariantes (`test_doctrine_settings_ssot.py` e `test_doctrine*.py`) e suite completa (`make app-test` com **100.00%** de cobertura em `src/`) aprovados sem falhas.
3. Todos os arquivos `.md` e `.mdc` listados no mapa de impacto sincronizados (`aether-surface-sync`) e validados via `test_agent_coverage_matrix.py`, sem valores obsoletos e sem emojis.