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

## Resultados nas quatro semanas

A RTX 4060 processou as 24.192 previsões das três variantes para os 8.064 ciclos, com as duas ordens das opções em cada previsão. O retorno abaixo usa unidades de stake simuladas e o payout líquido fixo de 78%, que exige 56,18% de acerto para atingir o equilíbrio.

- **Anterior, com os três vetos.** 1.100 WIN e 1.093 LOSS em 2.193 operações. Retorno de −10,72% por stake e −2,91 unidades por 100 ciclos. P&L de −235,00 unidades e drawdown máximo de 239,14 unidades.
- **V4, com os três vetos.** 395 WIN e 425 LOSS em 820 operações. Retorno de −14,26% por stake e −1,45 unidade por 100 ciclos. P&L de −116,90 unidades e drawdown máximo de 127,32 unidades.
- **Curta, com os três vetos.** 761 WIN e 778 LOSS em 1.539 operações. Retorno de −11,98% por stake e −2,29 unidades por 100 ciclos. P&L de −184,42 unidades e drawdown máximo de 188,72 unidades.

A diferença principal da rubrica curta em relação à V4 foi de −0,84 unidade por 100 ciclos, com IC95% pareado de −1,58 a −0,07. A diferença de retorno por stake foi de +2,27 pontos percentuais, com intervalo de −3,70 a +8,04 pontos percentuais. O aumento de 820 para 1.539 operações explica a perda agregada maior, apesar da menor perda média por stake.

Na rubrica curta, a faixa de score [0,558; 0,60) reuniu 2.273 decisões, com score médio de 57,55% e acerto de 49,32%. O score alto em relação ao ponto de equilíbrio da cotação admite ordens cujo acerto histórico ficou abaixo desse ponto.

Para a rubrica curta, os três vetos retiraram 171 WIN e 160 LOSS. Essas operações somavam −26,62 unidades ao payout de 78%. O ganho incremental estimado foi de +0,33 unidade por 100 ciclos, com intervalo de −0,09 a +0,73. Para a V4, os vetos retiraram 130 WIN e 174 LOSS, com melhora de +0,90 unidade por 100 ciclos e intervalo de +0,46 a +1,37.

A consulta ao TimescaleDB encontrou zero contratos conciliados na janela. Antes da etapa de cotação, a política com os três vetos manteve 2.328, 1.048 e 1.717 oportunidades sem cotação comprovada nas variantes anterior, V4 e curta. Os resultados financeiros desta janela descrevem a simulação. Os dados sustentam a correção de integridade da rubrica e mantêm em aberto a vantagem financeira em execução.

O resultado completo, com calibração por faixa, comparações pareadas e intervalos, está em `data/validacao-rubrica-fev2026/report.json`. SHA-256 das predições `e0fe64ce5fad3919d276dc32d4655628524b27bd4470e409cf5c9ea451e662df`.

## Validação prospectiva em sombra

O observador compara V4 e rubrica curta nos mesmos ciclos fechados e solicita propostas demo depois da inferência, uma por lado escolhido. As duas variantes usam a mesma proposta quando escolhem o mesmo lado. O caminho de cotação aceita exclusivamente `proposal`. Uma execução de uma janela deve usar um arquivo JSONL novo, com duração configurada antes do início.

```bash
p=/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe
"$p" -m tools.laya_shadow --device cuda --cycles 8064 --output .cache/laya-sombra-janela-01.jsonl
"$p" -m tools.laya_shadow_report .cache/laya-sombra-janela-01.jsonl \
  --output .cache/laya-sombra-janela-01-relatorio.json
```

O observador usa 250 velas M5 fechadas e o checkpoint descrito no protocolo. Cada proposta expõe `ask`, payout, spot e horários. O resultado hipotético compara o primeiro tick público após o recebimento da proposta com o último tick até 300 segundos após esse recebimento. O campo `relogio_proxy` identifica a convenção. Relatórios legados preservam a identificação pelo spot da proposta. O arquivo distingue cotação fora da janela, ausência de cotação, ausência de ticks e decisão fora do prazo. O retorno modela stake fixa, piso de payout, edge, derrapagem e política de veto com a proposta observada. A latência entre um aceite e o primeiro tick real de compra, a recotação de stake e a liquidação contratual só são observáveis em ordens efetivamente liquidadas.

A análise geral inclui sinais vetados, compara V4 e curta nos ciclos observáveis em ambas e apresenta cobertura juntamente com retorno e calibração. Dois recortes diagnosticam a hipótese de 7 de dezembro. O primeiro exige uma única vela na direção do sinal, spread EMA20–EMA50 contrário com magnitude de pelo menos 0,50 ATR, ADX10 de pelo menos 25 e diferença de DI10 contrária ao sinal. O segundo exige também que a mesma variante tenha escolhido o mesmo lado no ciclo M5 anterior com score abaixo do corte e cruzado o corte no ciclo atual. O relatório reaplica cada recorte como veto experimental e mede a diferença pareada de retorno sobre os mesmos ciclos. Os limiares desses recortes servem à medição.

Avaliar retorno por ciclo com payout cotado, IC95% por blocos de dias UTC e repetir em uma segunda janela cronológica antes de propor mudanças de seleção. Os resultados parciais mostram cobertura e diagnóstico. O observador pode ser interrompido e o relatório identifica ciclos sem resultado quando lê o JSONL parcial.


A compra demo de 7 de dezembro às 17h55 (horário de Brasília) perdeu US$ 24,35 no PUT. O TimescaleDB registrou entrada a 5.000,754 e saída a 5.003,670. O score de 58,24% superava o ponto de equilíbrio da cotação em cerca de 2,14 pontos percentuais. A última vela era a primeira de baixa contra a tendência, com ADX10 de 57,01 e spread positivo de 3,06 ATR. O veto macro existente exige três velas consecutivas na direção do sinal. A reaplicação do recorte de primeiro contraimpulso aos 72 contratos demo históricos conciliados encontrou duas operações, ambas perdedoras, com P&L agregado de −US$ 38,60. A amostra abrange versões distintas e contém somente contratos executados. O veto experimental precisa de observações prospectivas de ambos os lados da decisão.

## Frequência e custo de flexibilizar a seleção

Em 7 de dezembro, o trecho das 18h20 às 18h50 BRT continha sete decisões, todas PUT. Quatro ficaram abaixo do score mínimo, uma passou pelo score e foi vetada pelo doji, uma ficou sem edge após consultar a cotação e uma virou compra. O contrato demo comprado às 18h45, de ID `23106187479`, perdeu US$ 34,52. A corretora registrou entrada a 5.010,452 e saída a 5.011,733. O mercado subiu 1,281 ponto durante o contrato. O atraso do ciclo de inicialização ocorreu antes das sete inferências.

A inspeção complementar dos ticks públicos, usando o tick dois segundos após a fronteira e o tick na fronteira seguinte, indicou três WINs e quatro LOSSes hipotéticos se todos os PUTs fossem aceitos. Os dois vetos por doji e falta de edge retiraram LOSSes nesse proxy. Os preços e horários dos sinais pulados representam um cenário hipotético, pois não houve compras nesses casos.

O replay de frequência usa 2 a 15 de março de 2026 em UTC, depois das quatro semanas da comparação anterior. Ele congela as direções e os scores da rubrica curta em 4.032 decisões com 250 velas fechadas. Compara a política atual, corte de 55%, remoção do doji, veto do primeiro contraimpulso e a combinação entre remoção do doji e veto do primeiro contraimpulso. Em cada comparação só entram operações com edge estritamente positivo no payout líquido de referência (75%, 78% ou 82%). O resultado usa stake unitária e a direção do fechamento seguinte. O intervalo pareado por dia UTC mede a diferença de retorno por ciclo.

```bash
p=/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe
"$p" -m tools.laya_paired_data --start 1772409600 --end 1773619200 \
  --output .cache/laya-frequencia-marco.parquet
"$p" -m tools.laya_frequency_replay --candles .cache/laya-frequencia-marco.parquet \
  --start 1772409600 --end 1773619200 --output .cache/laya-frequencia-marco-relatorio.json
```

O log operacional diferencia falta de edge, stake calculada inviável e payout abaixo do mínimo. Quando o veto ocorre após consultar a proposta, o log econômico mostra payout líquido, equilíbrio e edge. Um veto técnico feito antes de cotar registra stake zero.

### Resultados do replay de frequência

Com payout líquido de 78%, a política atual permitiu 780 operações em 4.032 ciclos (19,35%), com 402 WINs, 378 LOSSes e retorno de −64,44 unidades (−8,26% por stake).

- **Corte de 55%.** As mesmas 780 operações a 75% e 78%. O requisito de edge continuou impondo probabilidade superior a 57,14% e 56,18%, respectivamente. A payout de 82%, o corte mais baixo liberou 165 operações, com P&L adicional de −17,58 unidades. IC95% da diferença de −0,835 a −0,030 unidade por 100 ciclos.
- **Sem doji.** 810 operações a 78%, um acréscimo de 30. As operações novas tiveram 17 WINs e 13 LOSSes, com P&L agregado de +0,26 unidade. IC95% da diferença de −0,250 a +0,257 unidade por 100 ciclos. Em payout de 75%, a remoção piorou o P&L em 1,50 unidade.
- **Veto no primeiro contraimpulso.** 658 operações a 78%, 122 a menos. A perda acumulada diminuiu 6,30 unidades e o retorno por stake piorou de −8,26% para −8,84%. IC95% da diferença de −0,226 a +0,547 unidade por 100 ciclos.
- **Sem doji e com veto no primeiro contraimpulso.** 687 operações a 78%, retorno agregado de −56,88 unidades e retorno por stake de −8,28%. IC95% da diferença de −0,284 a +0,651 unidade por 100 ciclos.

As alternativas ficaram negativas nos três payouts simulados. Os dados desta janela não sustentam alteração nos limiares de seleção ou no Kelly. O arquivo `.cache/laya-frequencia-marco-relatorio.json` contém as comparações completas e os intervalos. SHA-256 das velas públicas `d9419b8498b8400d72688327802e146a9c51f3d809e68573af07473202b94554`.

## Comparação direcional

A rubrica `5b425d1a1da12296` compara o fechamento da próxima vela M5 com o último fechamento já encerrado. CALL indica fechamento acima da referência e PUT indica fechamento abaixo. A narrativa traz spread, ADX e diferença de DI próximos ao início e distingue variação entre fechamentos, corpo da vela e extensão de faixa. Os termos CALL e PUT ficam na pergunta. O tokenizer do checkpoint preserva as duas opções nas duas ordens, com 20 tokens para CALL, 21 para PUT e 88 para cada pergunta completa.

O replay compara a nova versão com o commit `1b349515` nos mesmos 2.016 ciclos de 16 a 22 de março de 2026 em UTC, usando o checkpoint local já fixado e 250 velas fechadas por decisão. Mede acurácia direcional, Brier e variações pareadas. Empates de preço são contabilizados à parte. As probabilidades e lados são os produzidos pelo modelo nas duas ordens. O teste mede fechamento M5 e abrange todas as decisões antes da cotação e da seleção de entradas.

```bash
p=/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe
"$p" -m tools.laya_paired_data --start 1773619200 --end 1774224000 \
  --output .cache/laya-direcao-marco.parquet
"$p" -m tools.laya_direction_replay --candles .cache/laya-direcao-marco.parquet \
  --start 1773619200 --end 1774224000 --output .cache/laya-direcao-marco-relatorio.json
```

A descrição da posição em Bollinger também distingue proximidade de rompimento. Um fechamento só é descrito fora da faixa quando %B é maior que 1 ou menor que 0.

### Resultados

No trecho de 7 de dezembro das 18h20 às 19h05 BRT, a versão anterior produziu dez PUTs. A nova produziu dez CALLs e passou de três para sete acertos de fechamento. Às 18h45 e 19h00 os PUTs originais perderam pelos ticks da Deriv, e o novo lado apontou para a alta observada. Às 18h55, o fechamento seguinte subiu 0,123 ponto, enquanto o PUT executado ganhou pelos ticks (entrada 5.010,043 e saída 5.009,994).

Entre 16 e 22 de março, houve 1.014 altas e 1.002 baixas. A acurácia passou de 49,70% para 50,84%, com diferença de +1,14 ponto percentual e IC95% pareado de −0,20 a +2,58. Foram corrigidos 702 ciclos e degradados 679. O Brier de CALL mudou de 0,25228 para 0,25211. As previsões CALL subiram de 150 para 1.479 em 2.016 ciclos.

Na confirmação de 23 a 25 de março, com 864 ciclos, a acurácia passou de 50,81% para 50,46%, diferença de −0,35 ponto percentual com IC95% de −5,21 a +2,78. O Brier passou de 0,25310 para 0,25033. A rubrica esclarece o alvo e corrige contradições da narrativa. O ganho direcional ainda variou entre janelas e o modelo mostrou predominância de CALL nas duas.

Arquivos locais `.cache/laya-direcao-marco-final.json`, `.cache/laya-direcao-confirmacao-final.json` e `.cache/laya-direcao-sessao-final.json`. O ajuste de Bollinger reprocessou os ciclos cuja descrição mudou, preservando a composição dos lotes. Os demais contextos eram idênticos. As políticas de seleção, o Kelly e o checkpoint permanecem os mesmos.

Em 7 de dezembro às 22h55 BRT, a Deriv registrou o CALL demo `23121037599` com entrada a 5.006,865, saída a 5.004,286 e P&L de −US$ 4,13. O tick de entrada ficou 0,112 abaixo do fechamento de referência, favorável ao CALL. O score registrado foi 56,485%, para stake de US$ 4,13 e payout bruto de US$ 7,36. A execução respeitou a cotação. Em outro ciclo às 21h40, a sequência US$ 5,07, US$ 6,14 e US$ 6,26 oscilou por arredondamento do payout. O teste de regressão reproduz as três propostas e verifica que a quarta pode aceitar US$ 6,04 quando a nova cotação sustenta essa stake.

O replay dos quatro ciclos de 22h45 a 23h00 manteve CALL às 22h55 nas duas rubricas. Entre fechamentos M5, a rubrica atual acertou zero direções e a anterior acertou uma. Trata-se de quatro decisões consecutivas de uma sessão. O relatório local é `.cache/laya-direcao-incidente-2255.json`.

## Keltner isolado em sombra

O modo `--keltner` usa a rubrica operacional, as mesmas 250 velas M5 fechadas e a política lida de `config/settings.json`. Para cada decisão, avalia a política original e uma cópia com apenas `max_keltner_pct_b` zerado. A mesma proposta demo e a mesma sequência de ticks alimentam as duas avaliações. O relatório conta sinais liberados, WINs, LOSSes, falta de cotação ou ticks e retorno incremental por stake. A simulação usa stake unitária, payout cotado, edge positivo e derrapagem da proposta. A compra e a recotação final do Kelly não fazem parte do modo sombra.

```bash
p=/mnt/c/Users/victor-silveira/anaconda3/envs/deriv-api/python.exe
"$p" -m tools.laya_shadow --keltner --device cuda --cycles 2880 \
  --output .cache/laya-keltner-sombra-janela01.jsonl
"$p" -m tools.laya_shadow_report .cache/laya-keltner-sombra-janela01.jsonl \
  --output .cache/laya-keltner-sombra-janela01-relatorio.json
```

O diagnóstico retrospectivo reaplicou a política a 2.880 previsões da rubrica operacional de 16 a 25 de março de 2026, UTC. Com payout líquido fixo de 78%, banca de referência de US$ 9.881,41 para verificar se o Kelly admitia a stake mínima e P&L em stakes unitárias, retirar apenas Keltner passou de 300 a 392 operações elegíveis. As 92 adicionais tiveram 57 WINs, 35 LOSSes e +9,46 unidades. A diferença pareada estimada foi de +0,33 unidade por 100 ciclos, IC95% de −0,17 a +0,87. O rótulo retrospectivo compara fechamentos M5. O resultado está em `.cache/laya-keltner-retrospectivo.json`.
