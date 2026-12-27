# Validação da rubrica Laya em R_10

Este documento conserva o protocolo e os resultados dos estudos anteriores. Os executáveis de pesquisa e replay saíram deste checkout. O motor continua lendo manifestos e calibradores compatíveis fornecidos externamente.

## Protocolo prospectivo M1 para calibração contratual

### Comparador M1 integrado

Com o ambiente do motor ativo, configure `laya.execution_mode` como `"shadow"` em `config/settings.json` e execute `make app-run` (o comparador legado `--shadow-m1` foi aposentado conforme `ADR-005` em favor do `UnifiedShadowRuntime`). A sessão requer conta demo USD e propostas simultâneas CALL e PUT de US$ 1 no R_10, persistindo os registros em `artifacts/unified_shadow/records.jsonl` sem agendamento nem promoção automática.

O comparador registra a decisão original e usa os dois escores, a distância entre médias em ATR, RSI normalizado, eficiência e corpo direcional em ATR. Reserva os primeiros 28 dias para ajustar os modelos, elimina sobreposição com a última liquidação e congela os parâmetros. O Laya calibrado preserva o lado original e ajusta a probabilidade por regressão logística multinomial com os dois escores. Só participa em faixas de cinco pontos percentuais com pelo menos 200 exemplos em 14 dias UTC por lado. A regressão logística L2 e o Naive Bayes gaussiano usam o vetor completo. Empate é uma terceira classe e perde nos dois lados.

O gate 2/2 usa fechamentos M1. Cada carteira aplica o próprio gate, derrapagem, breakeven e Recovery com teto de 5%. O resultado hipotético usa o primeiro tick posterior ao início indicado pela proposta e o último até a expiração. O payout por dólar é extrapolado proporcionalmente à stake simulada. Não há recotação da stake variável nem conciliação de contrato em sombra. Os rótulos são proxies e não habilitam Kelly ou estudos formais.

O relatório compara o retorno por ciclo com abstenção e com o Laya original nas mesmas fronteiras. Exige duas janelas UTC completas de 28 dias separadas por um dia de purga, carteiras reiniciadas, IC95% inferior positivo nas duas comparações e pelo menos tantas entradas quanto a referência em cada janela. O bootstrap pareado usa 2.000 reamostragens de dias e semente 1729. Lacunas no teste impedem confirmação. O Brier usa apenas previsões disponíveis, inclusive as vetadas. Compare a cobertura antes de interpretar diferenças.

### Triagem em sombra

Mantenha `laya.execution_mode` em `shadow`. Escolha uma meia-noite UTC futura e use um diretório exclusivo para o estudo. A coleta registra 40.320 fronteiras M1, propostas demo de US$ 1 dos dois lados e resultados hipotéticos por ticks. As ablações medem o efeito de Keltner, da narrativa numérica, de Hurst e da sequência. Use o Python do projeto e o tokenizer da revisão fixada no SSOT.

A triagem usa diferença de retorno por ciclo em relação à abstenção, 2.000 réplicas por dia UTC e semente 1729. O limite inferior do IC95% deve ser positivo mesmo atribuindo perda de uma unidade a cada fronteira ausente ou resultado hipotético faltante de uma proposta elegível. O relatório mostra a cobertura separadamente e só divulga a média observada por ciclo com cobertura completa. Os controles de direção constante, aleatória e por sequência usam stake de US$ 1 e dispensam o gate do escore do candidato. O relatório registra a versão do modelo e da política. Resultados dessa fase são proxies e entram apenas no critério de triagem.

### Coleta e exportação demo

Crie um manifesto JSON para cada período, com `study_id` único e `model_version` copiado do relatório aprovado. Os epochs de início e fim são meias-noites UTC separadas por 2.419.200 segundos. Caminhos de artefatos são relativos ao manifesto. O manifesto fica em diretório local fora do Git e identifica a conta demo. Use `study_id` distinto de `demo-live`, reservado ao perfil operacional.

```json
{
  "protocol": 2,
  "signal_period_seconds": 60,
  "duration_seconds": 60,
  "study_id": "laya-ajuste-01",
  "account_id": "<conta demo USD>",
  "model_version": "<model_version do relatório de triagem>",
  "phase": "fit",
  "start_epoch": 1798761600,
  "end_epoch": 1801180800,
  "triage_report": "triagem.json"
}
```

Configure `laya.study_manifest` com o caminho do manifesto e selecione `demo_probe` explicitamente para a janela de ajuste. O probe usa somente WSS em conta demo USD verificada, US$ 1 por ordem, uma compra por fronteira, os filtros técnicos e os limites de risco. A Deriv determina o resultado do contrato estrito de um minuto. Empate conta como derrota para ambos os lados. Reembolsos preservam o P&L oficial e ficam fora do ajuste binário. Preserve o log da janela inteira, incluindo abstenções e pendências.

Exporte as observações do estudo em JSON no TimescaleDB que recebeu o log de auditoria do motor. Use uma conexão local já configurada para esse banco. O filtro por `laya_study_id` limita o extrato ao manifesto da conta demo. O horário da última gravação oficial permite purgar liquidações tardias.

```bash
psql -X -q -A -t --set=ON_ERROR_STOP=1 --set=study_id="$study_id" \
  --file=- > "$extrato_json" <<'SQL'
SELECT COALESCE(
  jsonb_agg(
    to_jsonb(a) || jsonb_build_object(
      'settlement_recorded_epoch',
      CASE WHEN a.settlement_source IN ('broker', 'profit_table')
           AND a.profit IS NOT NULL
           THEN ceil(extract(epoch FROM c.updated_at))::bigint
      END
    ) ORDER BY a.laya_signal_epoch
  ),
  '[]'::jsonb
)
FROM contract_label_audit AS a
JOIN contract_executions AS c USING (contract_id)
WHERE a.account_mode = 'demo'
  AND a.laya_signal_period_seconds = 60
  AND a.laya_contract_duration_seconds = 60
  AND a.laya_study_id = :'study_id';
SQL
```

Separe log, extrato e dataset por janela. O ajuste exige 200 contratos conciliados em pelo menos 14 dias UTC distintos por lado e faixa. Faixas sem suporte ficam bloqueadas. Se nenhuma faixa se qualificar, volte à sombra.

### Confirmação

Congele o calibrador e os parâmetros da política. Crie dois manifestos de 28 dias com identificadores distintos, `phase` igual a `confirm` e a chave `calibration` apontando para o mesmo `calibracao.json`. Inicie cada janela após o encerramento do período precedente e a última liquidação correspondente. Configure `laya.execution_mode = "kelly"` e `laya.study_manifest` para cada janela. Esse caminho continua limitado à conta demo USD e a US$ 1, com exigência de edge positivo na proposta final a partir do limite inferior da probabilidade calibrada.

A decisão usa o limite inferior do IC95% do retorno realizado por ciclo nas duas janelas. Ambas precisam ficar acima de zero. O relatório inclui cobertura, compras conciliadas, drawdown e Brier bruto e calibrado. Compra ainda sem desfecho ou fronteira ausente no diário torna a janela inconclusiva. Resultado negativo ou inconclusivo leva de volta à sombra. Um resultado positivo qualifica o perfil demo unitário estudado. O estudo formal opera exclusivamente em conta demo USD e com stake de US$ 1.

## Benchmark histórico M5 congelado

As decisões abrangem 2 de fevereiro a 1º de março de 2026, em UTC. O intervalo de epochs é [1769990400, 1772409600), com 8.064 fronteiras M5. O período antecede a criação deste repositório e é distinto das janelas de novembro e dezembro identificadas na auditoria do Laya. A avaliação é histórica.

- Usar o checkpoint local `ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5` de `convaiinnovations/laya`, `laya==0.5.5`, `vegaml=False`, as duas ordens da pergunta e 250 velas M5 consecutivas e fechadas por decisão.
- Comparar o contexto, as perguntas e os indicadores de `b51cb70f` e `a1ea5c49` com a narrativa V4 e a rubrica curta. A pergunta geral da V4 mantém a referência a `analysis`. Os textos curtos de cada opção foram fixados antes da leitura dos resultados.
  - CALL — `Below upper Keltner: close near high, positive CLV, small upper wick, rising EMA5/9 or MACD delta; or oversold rebound in an uptrend.`
  - PUT — `Above lower Keltner: close near low, negative CLV, small lower wick, falling EMA5/9 or MACD delta; or overbought pullback in a downtrend.`
- Aplicar a cada previsão a mesma política de `a1ea5c49` em duas condições. A política base desativa apenas os vetos de exaustão por Keltner, corpo em regime de Hurst baixo e sequência contra o spread macro. A política completa ativa os três. Essa comparação controla a seleção para medir o efeito do texto e, mantendo as previsões fixas, o efeito conjunto dos vetos.
- Simular com stake fixa de uma unidade, payout líquido de 0,78 e Kelly com edge estritamente positivo. O rótulo compara fechamentos consecutivos e conta empate como perda. Nos contratos conciliados, usar o mesmo ciclo, direção, ticks e payout efetivo. Informar a quantidade de oportunidades cuja cotação executável não pôde ser comprovada.
- Medir retorno por unidade apostada, retorno por ciclo, cobertura, drawdown aditivo em unidades, acerto e calibração nas faixas delimitadas por 0,50, 0,558, 0,60, 0,65, 0,695 e 1. Registrar ganhos e perdas removidos pelos vetos. Estimar IC95% reamostrando 28 dias UTC inteiros com reposição em 2.000 réplicas pareadas, semente 1729.
- A comparação primária é o retorno por ciclo de curta versus V4, ambas com política completa. Relatar também a diferença no retorno por stake e os demais contrastes como diagnósticos. Uma vantagem em conta demo ou real exige evidência de execução e cotações correspondentes. O experimento mantém os parâmetros operacionais em vigor.

## Reprodução offline do benchmark M5

A janela foi fixada antes da inferência. O Parquet coletado em `ticks_history` contém 8.314 velas, incluindo o aquecimento. SHA-256 de `candles.parquet` `f61f224fdb41908cbcb3c801e4d0f59bc86e6e2021fdf87c53b477015de56a72`. A consulta à view `contract_label_audit` filtrou `R_10`, conta demo, compra iniciada dentro da janela e payout bruto maior que o preço de compra. Retornou zero contratos. O JSON de entrada é `[]` e contém apenas o conjunto de contratos conciliados.

O benchmark usou o Parquet e o extrato coletados no ambiente Conda `deriv-api`.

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

O observador usa 250 velas M5 fechadas e o checkpoint descrito no protocolo. Cada proposta expõe `ask`, payout, spot e horários. O resultado hipotético compara o primeiro tick público após o recebimento da proposta com o último tick até 300 segundos após esse recebimento. O campo `relogio_proxy` identifica a convenção. Relatórios legados preservam a identificação pelo spot da proposta. O arquivo distingue cotação fora da janela, ausência de cotação, ausência de ticks e decisão fora do prazo. O retorno modela stake fixa, piso de payout, edge, derrapagem e política de veto com a proposta observada. A latência entre um aceite e o primeiro tick real de compra, a recotação de stake e a liquidação contratual só são observáveis em ordens efetivamente liquidadas.

A análise geral inclui sinais vetados, compara V4 e curta nos ciclos observáveis em ambas e apresenta cobertura juntamente com retorno e calibração. Dois recortes diagnosticam a hipótese de 7 de dezembro. O primeiro exige uma única vela na direção do sinal, spread EMA20–EMA50 contrário com magnitude de pelo menos 0,50 ATR, ADX10 de pelo menos 25 e diferença de DI10 contrária ao sinal. O segundo exige também que a mesma variante tenha escolhido o mesmo lado no ciclo M5 anterior com score abaixo do corte e cruzado o corte no ciclo atual. O relatório reaplica cada recorte como veto experimental e mede a diferença pareada de retorno sobre os mesmos ciclos. Os limiares desses recortes servem à medição.

Avaliar retorno por ciclo com payout cotado, IC95% por blocos de dias UTC e repetir em uma segunda janela cronológica antes de propor mudanças de seleção. Os resultados parciais mostram cobertura e diagnóstico. O observador pode ser interrompido e o relatório identifica ciclos sem resultado quando lê o JSONL parcial.

A compra demo de 7 de dezembro às 17h55 (horário de Brasília) perdeu US$ 24,35 no PUT. O TimescaleDB registrou entrada a 5.000,754 e saída a 5.003,670. O score de 58,24% superava o ponto de equilíbrio da cotação em cerca de 2,14 pontos percentuais. A última vela era a primeira de baixa contra a tendência, com ADX10 de 57,01 e spread positivo de 3,06 ATR. O veto macro existente exige três velas consecutivas na direção do sinal. A reaplicação do recorte de primeiro contraimpulso aos 72 contratos demo históricos conciliados encontrou duas operações, ambas perdedoras, com P&L agregado de −US$ 38,60. A amostra abrange versões distintas e contém somente contratos executados. O veto experimental precisa de observações prospectivas de ambos os lados da decisão.

## Frequência e custo de flexibilizar a seleção

Em 7 de dezembro, o trecho das 18h20 às 18h50 BRT continha sete decisões, todas PUT. Quatro ficaram abaixo do score mínimo, uma passou pelo score e foi vetada pelo doji, uma ficou sem edge após consultar a cotação e uma virou compra. O contrato demo comprado às 18h45, de ID `23106187479`, perdeu US$ 34,52. A corretora registrou entrada a 5.010,452 e saída a 5.011,733. O mercado subiu 1,281 ponto durante o contrato. O atraso do ciclo de inicialização ocorreu antes das sete inferências.

A inspeção complementar dos ticks públicos, usando o tick dois segundos após a fronteira e o tick na fronteira seguinte, indicou três WINs e quatro LOSSes hipotéticos se todos os PUTs fossem aceitos. Os dois vetos por doji e falta de edge retiraram LOSSes nesse proxy. Os preços e horários dos sinais pulados representam um cenário hipotético, pois não houve compras nesses casos.

O replay de frequência usa 2 a 15 de março de 2026 em UTC, depois das quatro semanas da comparação anterior. Ele congela as direções e os scores da rubrica curta em 4.032 decisões com 250 velas fechadas. Compara a política atual, corte de 55%, remoção do doji, veto do primeiro contraimpulso e a combinação entre remoção do doji e veto do primeiro contraimpulso. Em cada comparação só entram operações com edge estritamente positivo no payout líquido de referência (75%, 78% ou 82%). O resultado usa stake unitária e a direção do fechamento seguinte. O intervalo pareado por dia UTC mede a diferença de retorno por ciclo.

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

O diagnóstico retrospectivo reaplicou a política a 2.880 previsões da rubrica operacional de 16 a 25 de março de 2026, UTC. Com payout líquido fixo de 78%, banca de referência de US$ 9.881,41 para verificar se o Kelly admitia a stake mínima e P&L em stakes unitárias, retirar apenas Keltner passou de 300 a 392 operações elegíveis. As 92 adicionais tiveram 57 WINs, 35 LOSSes e +9,46 unidades. A diferença pareada estimada foi de +0,33 unidade por 100 ciclos, IC95% de −0,17 a +0,87. O rótulo retrospectivo compara fechamentos M5. O resultado está em `.cache/laya-keltner-retrospectivo.json`.
