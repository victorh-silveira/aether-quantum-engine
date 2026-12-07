# Validação pareada da rubrica Laya em R_10 M5

## Protocolo congelado antes da inferência

As decisões abrangem 2 de fevereiro a 1º de março de 2026, em UTC. O intervalo de epochs é [1769990400, 1772409600), com 8.064 fronteiras M5. O período antecede a criação deste repositório e é distinto das janelas de novembro e dezembro identificadas na auditoria do Laya. A avaliação é histórica.

- Usar o checkpoint local `ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5` de `convaiinnovations/laya`, `laya==0.5.5`, `vegaml=False`, as duas ordens da pergunta e 250 velas M5 consecutivas e fechadas por decisão.
- Comparar o contexto, as perguntas e os indicadores de `b51cb70f` e `a1ea5c49` com a narrativa V4 e a rubrica curta. A pergunta geral da V4 mantém a referência a `analysis`. Os textos curtos de cada opção foram fixados antes da leitura dos resultados.
  - CALL — `Below upper Keltner: close near high, positive CLV, small upper wick, rising EMA5/9 or MACD delta; or oversold rebound in an uptrend.`
  - PUT — `Above lower Keltner: close near low, negative CLV, small lower wick, falling EMA5/9 or MACD delta; or overbought pullback in a downtrend.`
- Aplicar a cada previsão a mesma política de `a1ea5c49` em duas condições. A política base desativa apenas os vetos de exaustão por Keltner, corpo em regime de Hurst baixo e sequência contra o spread macro. A política completa ativa os três. Essa comparação controla a seleção para medir o efeito do texto e, mantendo as previsões fixas, o efeito conjunto dos vetos.
- Simular com stake fixa de uma unidade, payout líquido de 0,78 e Kelly com edge estritamente positivo. O rótulo compara fechamentos consecutivos e conta empate como perda. Nos contratos conciliados, usar o mesmo ciclo, direção, ticks e payout efetivo. Informar a quantidade de oportunidades cuja cotação executável não pôde ser comprovada.
- Medir retorno por unidade apostada, retorno por ciclo, cobertura, drawdown aditivo em unidades, acerto e calibração nas faixas delimitadas por 0,50, 0,558, 0,60, 0,65, 0,695 e 1. Registrar ganhos e perdas removidos pelos vetos. Estimar IC95% reamostrando 28 dias UTC inteiros com reposição em 2.000 réplicas pareadas, semente 1729.
- A comparação primária é o retorno por ciclo de curta versus V4, ambas com política completa. Relatar também a diferença no retorno por stake e os demais contrastes como diagnósticos. Uma vantagem em conta demo ou real exige evidência de execução e cotações correspondentes. O experimento mantém os parâmetros operacionais em vigor.

## Reprodução

A janela foi fixada antes da inferência. O Parquet coletado em `ticks_history` contém 8.314 velas, incluindo o aquecimento. SHA-256 de `candles.parquet` `f61f224fdb41908cbcb3c801e4d0f59bc86e6e2021fdf87c53b477015de56a72`. A consulta à view `contract_label_audit` filtrou `R_10`, conta demo, compra iniciada dentro da janela e payout bruto maior que o preço de compra. Retornou zero contratos. O JSON de entrada é `[]` e contém apenas o conjunto de contratos conciliados.

Execute a partir da raiz do projeto no ambiente Conda `deriv-api`:

```bash
p=/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe
d=data/validacao-rubrica-fev2026
"$p" -m tools.laya_paired_data --start 1769990400 --end 1772409600 \
  --output "$d/candles.parquet"
printf '[]\n' > "$d/contracts.json"
"$p" -m tools.laya_paired_inference --candles "$d/candles.parquet" \
  --start 1769990400 --end 1772409600 --output "$d/predictions.jsonl" --device cuda --batch-size 16
"$p" -m tools.laya_paired_report --candles "$d/candles.parquet" \
  --start 1769990400 --end 1772409600 --predictions "$d/predictions.jsonl" \
  --contracts "$d/contracts.json" --output "$d/report.json"
```

O replay usa apenas os pesos em cache. O manifesto adjacente registra checkpoint, textos, dados e ambiente numérico. A retomada exige o mesmo manifesto e um prefixo de lotes completos. O relatório exige todas as previsões das três variantes para os ciclos elegíveis. A inferência em lote pode produzir diferenças numéricas em relação a chamadas unitárias.
