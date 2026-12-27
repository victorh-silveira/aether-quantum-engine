# Decisão Arquitetural de Hardware: CPU, GPU CUDA e Kernel Rust (Fase 7)

- **Checkpoint avaliado:** `convaiinnovations/laya` (revisão `ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5`)
- **Rubrica:** `05818d1990d572f5`
- **Fixture representativa:** `docs/benchmarks/fixture_r10_m1_contexts.json` (255 velas M1 sintéticas determinísticas do `R_10`, janelas de 250 barras e 5 fronteiras)
- **Hardware medido:** CPU host e `NVIDIA GeForce RTX 4060` (8 GiB VRAM)

## 1. Comparativo Real de Inferência Simétrica (Laya System 1)

| Dispositivo / Precisão | Cold Start (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Máx (ms) | VRAM Aloc. (MB) | Cabe na janela 15s? | Dif. Média Score | Dif. Máx Score | Divergência Decisão |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `cuda / bf16` | — | 95.50 | 95.80 | 95.85 | 95.86 | 2356.10 | Sim | 0.00000 | 0.00000 | 0.00% |
| `cuda / fp16` | — | 95.70 | 98.98 | 100.10 | 100.38 | 2356.10 | Sim | 0.00000 | 0.00000 | 0.00% |
| `cuda / fp32` | 6764.18 | 104.31 | 112.03 | 116.86 | 118.07 | 2332.09 | Sim | 0.00000 | 0.00000 | 0.00% |
| `cpu / fp32` | 5684.53 | 5230.90 | 5374.26 | 5388.92 | 5392.59 | 0.00 | Sim | 0.00234 | 0.00505 | 0.00% |

## 2. Política de Fallback CPU (`evaluate_cpu_fallback`)

- A janela operacional de entrada M1 é `15_000 ms` (`entry_window_seconds = 15`), com orçamento seguro de `80%` (`12_000 ms`) antes de cotação e envio.
- O `p99` medido em `cpu/fp32` foi `5388.92 ms` (`~45%` do orçamento de `12_000 ms`), portanto o fallback para CPU **cabe na janela** e é permitido por `evaluate_cpu_fallback` quando a GPU estiver indisponível.
- Caso o `p99` medido em outro host ultrapasse `12_000 ms` (ou seja inválido), `evaluate_cpu_fallback` retorna `allow_execution=False` (`fallback_cpu_excede_janela`) e o motor deve **abster**.

## 3. Instância Laya Compartilhada vs Separada

- Cada instância `LayaDecisionAdapter` carregada em CUDA consome **`~2332 MB` (`~2.28 GiB`)** de VRAM alocada.
- Em uma GPU de `8 GiB`, manter duas instâncias independentes (motor operacional + `Observer` de sombra) consome `~4.66 GiB` apenas para pesos e ativações do Laya, além de competir por memória.
- **Decisão:** consolidar para uma instância compartilhada em CUDA quando ambos rodarem no mesmo dispositivo, preservando lock/fila assíncrona serializada para não haver contenção simultânea na mesma GPU.

## 4. Pipeline Tabular Offline e Kernel Rust vs Python/NumPy

Medições registradas em `docs/benchmarks/pipeline_and_rust_benchmark.json`:

- **Treino tabular (300 amostras x 12 features):** `naive_bayes = 1.51 ms`, `gbm = 208.11 ms`, `logistic = 867.21 ms`.
- **Calibração multiclasse (temperatura):** `4.92 ms`.
- **Bootstrap em blocos pareados (500 réplicas):** `0.40 ms`.
- **Exportação Parquet (Polars, 300 linhas):** `16.19 ms`.
- **Ring buffer 10.000 ticks + volatilidade realizada (Python `deque` + NumPy):** `1.90 ms` (`rust_extension_built: false` no ambiente Conda de runtime).

**Decisão sobre Rust (`native/aether_core`):**
- Em um ciclo operacional de `60_000 ms` (velas M1), o processamento em Python/NumPy de `10.000` ticks leva `1.90 ms` (`< 0.004%` do ciclo).
- **Decisão:** manter `native/aether_core` apenas como componente opcional já coberto pelo CI Rust (`CI - Rust` / `CI - SAST (Rust)`), sem tornar a compilação nativa obrigatória no runtime Python enquanto não houver gargalo de microestrutura de alta frequência que justifique o custo de distribuição de wheels.
