# Baseline de Arquitetura Quantitativa (Fase 0)

Data: 26/12/2026
Baseline Git original: `main` (`10de124b3220feb8201f6226b5c44e38d961dada`)
Baseline de remediacao: `main` (`528201c0b39e369c8e8b202c1381626e28ae5253`, PR #10)
Hash `config/settings.json` (PR 1): `32e8327d9b892cb89a111749a9fe832100fa3ed0b07d219c7e54176eff1a3576`
Revisao Laya: `convaiinnovations/laya@ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5`
Referencias de governanca: plano quantitativo (25/12/2026) e matriz de conformidade (26/12/2026).
Escopo ativo: **`R_10`**, velas **M1 (60s)**, contratos **Rise/Fall de 1 minuto (`CALL`/`PUT`)**, conta **demo**.

## 0. Decisoes de Governanca (D1-D16)

| ID | Tema | Status | Definicao Ativa |
| --- | --- | --- | --- |
| D1 | Freios de sessao | Aprovada (PR 1) | `stop_loss_pct=0.02`, `max_drawdown_pct=0.03`, `max_trades_per_session=40`, `max_consecutive_losses=3`, `cooldown_seconds=300.0`, `max_quote_age_decision_seconds=2.0`, `max_quote_age_send_seconds=3.0`, `max_tick_age_seconds=2.0`, `required_candles=250` |
| D2 | Freios diarios | Aprovada (PR 1) | `max_daily_loss_pct=0.02`, `max_trades_per_day=40` (contando aberturas + liquidacoes para auditoria) |
| D3 | Fuso diario | Aprovada (PR 1) | `America/Sao_Paulo` com epochs persistidos em UTC |
| D4 | PnL zero | Aprovada (PR 1) | `pnl == 0` preserva `consecutive_losses` e `last_loss_epoch` |
| D5 | Kill-switch dinamico | Aprovada (PR 1) | Redis `redis.asyncio` (timeout 1s, fail-closed `kill_switch_unavailable`, trilha `:audit`; reconciliacao liberada) |
| D6 | Stake minima fixa | Aprovada (PR 1) | `risk_management.sizing.mode = "fixed_min"`, `stake_min` exata, sem Kelly/Recovery/Paroli/requote/retry |
| D7-D16 | Dataset, calibracao, sombra, benchmark, spike | Pendente (PRs 2-7) | Enderecamento planejado nos PRs subsequentes da remediacao |

## 1. Alvo Operacional vs Alvo Contratual

| Eixo | Alvo Legado | Alvo Contratual Primario |
| --- | --- | --- |
| Definicao | Proximo fechamento M1 vs ultimo fechamento | Tick de saida apos 60s vs tick de entrada |
| Empate | Desempate sintetico (`ema_20 >= ema_50`) | Terceira classe `EMPATE` (perde nos dois lados) |
| Decisor | Score bruto Laya | Probabilidades calibradas `P(CALL)`, `P(PUT)`, `P(EMPATE)` com EV conservador e abstencao |

## 2. Mapeamento Semantico de Indicadores (`fv-m1-v1`)

Os periodos configurados em `config/settings.json` sao em barras **M1**. Os nomes legados foram preservados apenas na borda de compatibilidade:

| Nome Legado | Nome Semantico (`FeatureVector`) | Periodo Real (M1) | Familia |
| --- | --- | --- | --- |
| `ema_20` | `ema_15` | 15 barras (15 min) | `trend` |
| `ema_9` | `ema_8` | 8 barras (8 min) | `trend` |
| `rsi_14` | `rsi_10` | 10 barras (10 min) | `momentum` |
| `rsi_7` | `rsi_4` | 4 barras (4 min) | `momentum` |
| `atr_14` | `atr_8` | 8 barras (8 min) | `volatility` |
| `atr_50` | `atr_34` | 34 barras (34 min) | `volatility` |
| `adx_14` | `adx_8` | 8 barras (8 min) | `regime` |
| `adx_20` | `adx_12` | 12 barras (12 min) | `regime` |
| `bollinger_pct_b` | `bollinger_pct_b_16` | 16 barras, 2.0 desvios | `volatility` |
| `hurst_14` | `hurst_24` | 24 barras | `regime` |
| `efficiency_ratio` | `efficiency_ratio_8` | 8 barras | `regime` |
| `session_zscore` | `zscore_36` | 36 barras | `volatility` |

## 3. Classificacao de Dependencias e Infraestrutura

| Componente | Classificacao | Papel |
| --- | --- | --- |
| Python 3.13 + `asyncio` | Manter (runtime) | Orquestracao, clientes Deriv, inferencia e timers |
| `laya==0.5.5` + PyTorch CUDA | Manter (runtime) | Sensor/desafiante na RTX 4060 8 GB com fallback explicito |
| Redis | Manter (infra) | Estado efemero, locks e fila de liquidacao |
| TimescaleDB | Manter (infra) | Auditoria operacional e historico consultavel |
| Prometheus + Grafana + OTel | Manter (infra) | Saude, latencia, drift e metricas de modelo |
| Polars / Arrow / Parquet / DuckDB | Pesquisa | Snapshots imutaveis e analise SQL local |
| `scikit-learn` / `SciPy` / `statsmodels` / `arch` | Pesquisa (opcional) | Baselines tabulares, calibracao e bootstrap por blocos |
| MinIO / Tempo local | Opcional | Fora do caminho critico local ate necessidade multi-host |
| Rust (`aether_core_rs`) | Decisao pendente | Manter apenas kernels estreitos e mensuraveis |
| Go | Nao introduzir | Nao resolve gargalo estatistico |

## 4. Divisao de Hardware

- **CPU:** orquestracao `asyncio`, indicadores/features M1, DuckDB/Polars, estatistica, modelos tabulares, calibracao, bootstrap por blocos, Redis/Timescale/observabilidade.
- **RTX 4060 8 GB:** inferencia Laya ao vivo (FP16/BF16 ~0,84 GB de pesos), geracao historica de scores em batch e eventual fine-tuning leve (head/LoRA) apenas apos provar valor dos scores congelados.

## 5. Registro de Experimentos e Promocao

Todo experimento deve registrar em manifesto imutavel:
- `experiment_id`, intervalo UTC, hashes SHA-256 dos arquivos;
- commit Git, hash de `config/settings.json`, `feature_version`, versao de rubrica e revisao do Laya;
- contagem de fronteiras esperadas, observadas e ausentes (lacunas explicitas);
- comparacao pareada contra **abstencao** e **baseline sem Laya**;
- promocao estritamente manual: `sombra -> demo stake minima fixa -> demo controlada -> revisao`.
