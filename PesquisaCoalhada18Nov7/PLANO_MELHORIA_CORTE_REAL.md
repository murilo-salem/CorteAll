# Plano de trabalho — predição do corte com os 15 ensaios existentes

## Objetivo e referência

Minimizar, em minutos, a diferença absoluta entre um único alerta operacional e a última leitura do ensaio. A aba `Agregado de dados` de `TestesReais09Setembro.xlsx` é a referência primária. Os logs individuais servem para auditoria e sensibilidade, sem serem tratados como ensaios independentes. O tempo final é um rótulo substituto: não há medição independente de firmeza ou autorização de corte.

## Protocolo de avaliação

1. Reproduzir o carregamento e registrar lacunas, tempos inferidos e divergências com os logs.
2. Simular leituras e relógio em ordem cronológica. Um alerta confirmado não pode ser adiado por leituras subsequentes. Se a política não confirmou um horário antes do fim das entradas disponíveis, registrar `não observável`; nunca converter a previsão pendente em alerta medido.
3. Comparar políticas que confirmam um horário até 15 minutos: congelamento em 5, 10, 12,5 ou 15 min; estabilidade das previsões; e limiar de tempo restante com confirmação. Mostrar separadamente cobertura de políticas tardias sem compromisso obrigatório.
4. Usar validação externa leave-one-ensaio-out. Escolher hiperparâmetros, atributos e política somente em dobras internas agrupadas por ensaio. Conservar relógio e Ridge anterior como referências sob a mesma simulação corrigida.

## Experimentos

- Sinal bruto, suavização causal em múltiplas escalas e remoção causal moderada de picos; janelas baseadas em tempo real para preservar lacunas.
- Atributos de relógio, sinal e combinação; subida recente, inclinação, curvatura, variabilidade, amplitude e marcos detectados causalmente.
- Reavaliar famílias já implementadas e testar modelos regularizados, regressão robusta, quantis, árvores, vizinhos, fase, DTW, processos gaussianos, transformações convolucionais aleatórias e modelos neurais quando o custo permitir.
- Augmentation de amplitude, ruído temporal, perda de leituras, escala de tempo e mixup somente em treino. Comparar com controles de amostragem e duplicação idênticos e ajustar pesos para que cada ensaio tenha a mesma contribuição.
- Diagnosticar convergência dos modelos neurais e testar escala de rótulo, capacidades e sementes, sem declarar fracasso da família a partir de um único ajuste ruim.
- Auditar os logs, recuperar apenas tempos com correspondência inequívoca e avaliar variantes dos dados como sensibilidade.

## Execução e entrega

Busca determinística, com limite de quatro horas de experimentos, resultados parciais persistidos e retomada possível. Cobrir as frentes antes de aprofundar vencedores. Produzir previsões por ensaio, horário de confirmação e alerta, cobertura, MAE, mediana, maior erro, viés e proporção dentro de 0,5/1/2 min; relatório com limitações e artefato reproduzível. Só substituir a recomendação anterior se a comparação sob o mesmo protocolo indicar menor MAE sem piorar o maior erro.

O valor histórico de 1,19 min foi obtido com uma simulação que contabiliza horários pendentes ao terminar a série. Ele permanece identificado como histórico e não será usado como pontuação operacional validada.

## Estado da implementação

Concluída em `coalhada/analysis/real_cut_operational.py`, `real_cut_raw_audit.py` e `real_cut_neural_check.py`. Foram avaliadas 50 configurações de modelos, 13 políticas, quatro arquiteturas neurais em validação aninhada e três sementes para arquiteturas finalistas. O seletor aninhado obteve MAE de 1,220 min; o Ridge fixo aos 15 min, 1,133 min. Este último permanece recomendado sob o critério de MAE menor sem piorar o maior erro. Resultados e limitações: [RELATORIO_CORTE_OPERACIONAL.md](RELATORIO_CORTE_OPERACIONAL.md).

Rodada posterior concluída em `real_cut_followup.py` e `real_cut_cde_check.py`: mais 28 candidatos/controles de alinhamento, fases, augmentation e interpolação, além de Neural CDE em duas larguras e três sementes. A melhor interpolação fixa teve MAE exploratório de 1,042 min, mas pior caso ligeiramente maior; a seleção aninhada dos novos candidatos teve MAE de 1,149 min. O Ridge operacional permanece recomendado. Detalhes e reproduções: [RELATORIO_CORTE_FOLLOWUP.md](RELATORIO_CORTE_FOLLOWUP.md).

Uma rodada adicional avaliou prazos de compromisso até 18 min, 148 configurações de regressão linear/funcional/kernel e processos gaussianos, políticas em duas etapas e arredondamento do alerta à cadência. A regra experimental fixa aos 17 min com grade de 0,5 min atingiu MAE de 0,903 min e pior erro de 2,460 min; a escolha interna focada entre prazos/grades obteve MAE de 0,969 min. O artefato novo foi salvo separadamente, sem substituir o anterior, porque essa política foi descoberta nos mesmos 15 ensaios. Ver [RELATORIO_CORTE_SUBMINUTO.md](RELATORIO_CORTE_SUBMINUTO.md).
