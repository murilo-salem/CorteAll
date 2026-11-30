# Relatório técnico — dataset reológico e prova de conceito LB

## Resumo executivo

O arquivo `Milk.xlsx` é útil para calibrar um **proxy de tempo até firmeza reológica**, mas não contém a variável necessária para determinar o ponto ótimo industrial de corte. Em particular, ele sustenta a relação:

\[
T_{G'=20\,Pa} \approx 1{,}413\,T_{IE}
\]

onde `Time IE` é o instante de máxima taxa de desenvolvimento de elasticidade e `Time (G'=20Pa)` é o instante em que a coalhada alcança 20 Pa. Após a exclusão de um registro temporalmente inconsistente, esse modelo de um único parâmetro tem MAE de 1,637 min, RMSE de 2,340 min e \(R^2=0{,}8721\).

Este resultado é uma base experimental para priorizar \(\beta\approx1{,}41\) na PoC. Contudo, ele **não valida** que o máximo da derivada do sinal óptico LB coincida com `Time IE`, e tampouco prova que atingir 20 Pa seja o corte que maximiza rendimento, umidade ou qualidade.

## Escopo e fontes

Este relatório distingue duas fontes de evidência:

1. **Dataset experimental reológico:** `Milk.xlsx`, analisado diretamente neste projeto.
2. **PoC de light backscatter (LB):** implementação em `coalhada/`, que usa perfis sintéticos e modelos parametrizados a partir de literatura.

As métricas de cada fonte não são intercambiáveis. O \(R^2\) reológico mede a previsão de `T20` por `Time IE`; o \(R^2\) da PoC mede o ajuste de uma sigmoide aos seus próprios sinais sintéticos ruidosos.

## Dataset experimental

### Estrutura

`Milk.xlsx` possui 303 registros e 15 colunas, em uma única planilha (`Group4`). As variáveis principais são:

| Variável | Interpretação neste relatório |
|---|---|
| `Gelation time (min)` | RCT, início da gelificação |
| `Time IE (min)` | instante do máximo \((d\log G'/dt)_{max}\) |
| `IE (min-1)` | magnitude da taxa máxima |
| `Time (G'=20Pa)(min)` | tempo para alcançar 20 Pa |
| `G'35°C/48min (Pa)` | firmeza final observada no ensaio |
| `G' 1Hz`, `G'' 1Hz`, `tanδ`, viscosidade complexa e tensão de escoamento | propriedades finais da rede |

A distribuição por raça, sistema e ano é:

| Raça | Sistema | Ano | Registros |
|---|---|---:|---:|
| Alpine | Extensivo | 2022 | 47 |
| Alpine | Intensivo | 2022 | 42 |
| Alpine | Intensivo | 2023 | 44 |
| Skopelos | Extensivo | 2022 | 32 |
| Skopelos | Extensivo | 2023 | 51 |
| Skopelos | Intensivo | 2022 | 40 |
| Skopelos | Intensivo | 2023 | 47 |

Há 170 registros Skopelos e 133 Alpine. A coluna de identificação contém 212 animais identificáveis distintos e seis linhas marcadas como `ΝΑ`; portanto, não se deve tratar as 303 linhas como observações independentes.

### Qualidade e limitações dos dados

- Há 232 registros com `Time (G'=20Pa)` numérico; 71 não possuem esse desfecho.
- Sessenta e nove linhas codificam `Gelation time` como `No coagulation`.
- O registro do animal `1569/34` (Skopelos, extensivo, 2023) é temporalmente impossível: `RCT=24,0 min` e `T20=20,2 min`. Ele é marcado como `QC_FAIL` e excluído das análises de tempo até 20 Pa.
- O bloco Alpine/intensivo/2022 possui 42 de 42 registros sem `T20`; Alpine/intensivo/2023 tem 24 de 44 sem esse valor. Essa assimetria deve ser investigada antes de uma interpretação biológica ou de um treino supervisionado.
- Existem repetições por animal. Avaliação preditiva deve separar grupos por `ANIMAL_ID` (por exemplo, `GroupKFold`), e linhas com `ANIMAL_ID=ΝΑ` não devem participar de uma avaliação longitudinal agrupada.
- O arquivo contém parâmetros-resumo, não as séries temporais brutas de \(G'(t)\), \(G''(t)\) ou LB(t). Portanto, não permite testar diretamente a equivalência entre eventos ópticos e reológicos.
- A composição do arquivo não coincide exatamente com as contagens Skopelos descritas no artigo associado e inclui registros Alpine. A proveniência deve registrar que ele pode combinar experimentos, material adicional ou exclusões editoriais.

## Análise reológica

### População analisada

As métricas abaixo usam os 231 registros com `T20` numérico após remover o único `QC_FAIL` (`T20 < RCT`).

| Parâmetro | Média (min ou Pa) | Mediana (min ou Pa) |
|---|---:|---:|
| RCT / `Gelation time` | 17,342 | 16,500 |
| `Time IE` | 18,134 | 17,500 |
| `Time (G'=20Pa)` | 25,592 | 24,500 |
| \(G'\) a 35 °C / 48 min | 108,554 | 109,000 |
| Atraso RCT → T20 | 8,250 min | 7,500 min |
| Atraso RCT → Time IE | 0,792 min | 0,500 min |

A correlação entre RCT e `Time IE` é muito alta (\(r=0{,}9888\)). O pico de taxa ocorre, em média, próximo ao início da gelificação, enquanto o alcance de 20 Pa demanda cerca de oito minutos adicionais.

### Regra multiplicativa para T20

Foi ajustado o modelo sem intercepto:

\[
T_{20}=\beta T_{IE}
\]

| Métrica | Todos os dados QC válidos | Somente Skopelos |
|---|---:|---:|
| Número de registros | 231 | 164 |
| \(\beta\) ajustado | 1,4134 | 1,4176 |
| Mediana de \(T_{20}/T_{IE}\) | 1,3800 | 1,3861 |
| Percentil 5–95 do ratio | 1,274–1,618 | 1,276–1,614 |
| MAE | 1,637 min | — |
| RMSE | 2,340 min | — |
| \(R^2\) | 0,8721 | — |

Assim, a prior operacional experimental é:

\[
\boxed{T_{20}\approx1{,}41\,T_{IE}}
\]

O fator individual não é constante: \(r(T_{20}/T_{IE},G'_{max})=-0{,}5363\). Géis finais mais fracos tendem a requerer multiplicador maior para atingir 20 Pa. O exemplo mais extremo é `1674/34`, com `RCT=13,5`, `Time IE=13,5`, `T20=37,0` e \(\beta=2{,}741\): a gelificação ocorreu cedo, mas a rede se desenvolveu lentamente.

## Resultados do experimento atual

O experimento executado nesta etapa avaliou se o instante de máxima taxa de desenvolvimento reológico (`Time IE`) prevê o instante em que a coalhada alcança \(G'=20\) Pa (`T20`). O objetivo foi calibrar um fator multiplicativo experimental para uso futuro como hipótese no algoritmo óptico.

### Protocolo de análise

1. Selecionar os 232 registros com `T20` numérico.
2. Aplicar a regra de qualidade temporal `T20 >= RCT`.
3. Excluir o único registro reprovado (`1569/34`), resultando em 231 amostras analisadas.
4. Ajustar, sem intercepto, \(T_{20}=\beta T_{IE}\).
5. Calcular erro absoluto médio, RMSE e \(R^2\) no mesmo conjunto; estes valores descrevem ajuste descritivo, não validação independente.

### Resultado principal

\[
\boxed{T_{20}=1{,}4134\,T_{IE}}
\]

| Indicador | Resultado |
|---|---:|
| Amostras elegíveis | 232 |
| Exclusões QC | 1 |
| Amostras analisadas | 231 |
| \(\beta\) experimental | 1,4134 |
| MAE | 1,637 min |
| RMSE | 2,340 min |
| \(R^2\) | 0,8721 |
| Intervalo individual de β, percentil 5–95 | 1,274–1,618 |

O modelo explica aproximadamente 87,2% da variabilidade observada em `T20`. Em termos operacionais, uma detecção de evento em 18,0 min produz previsão central de 25,4 min para atingir 20 Pa. A dispersão individual recomenda comunicar uma faixa, e não apenas um instante único.

### Resultado de robustez por raça

Ao restringir a análise às 164 amostras Skopelos que passaram no QC, o fator é \(\beta=1{,}4176\), praticamente idêntico ao resultado global. Isso reduz a chance de que o fator de aproximadamente 1,41 seja apenas um artefato da mistura entre raças, mas não substitui validação externa ou por grupos de animais.

### Experimento de rede neural — validação por animal

Foi executado um experimento adicional para prever `T20` com uma rede neural MLP. Para evitar vazamento entre medições repetidas, a avaliação usou `GroupKFold` com cinco folds agrupados por `ANIMAL_ID`. A rede recebeu somente informações disponíveis até ou próximo da gelificação: RCT, `Time IE`, IE, raça, sistema de criação e ano. As propriedades finais do gel foram excluídas.

Após o QC temporal e a remoção das seis linhas sem ID agrupável, foram avaliadas 225 amostras de 171 animais. Todas as métricas abaixo são calculadas em previsões fora de amostra (out-of-fold).

| Modelo | \(R^2\) out-of-fold | MAE (min) | RMSE (min) |
|---|---:|---:|---:|
| Regra experimental \(1{,}4134\times T_{IE}\) | 0,8717 | 1,634 | 2,350 |
| Regressão linear | **0,8729** | **1,556** | **2,339** |
| Rede neural MLP (16, 8) | 0,8418 | 1,748 | 2,609 |

Neste conjunto pequeno, a rede neural não superou o baseline: seu \(R^2\) é inferior em 0,0311 ao da regressão linear e em 0,0299 ao da regra multiplicativa. O resultado é reproduzível com semente fixa (`random_state=42`), mas não constitui evidência para trocar o modelo simples por uma rede neural. As métricas detalhadas por fold e as previsões estão em `coalhada/output/t20_neural_metrics.csv` e `coalhada/output/t20_neural_oof_predictions.csv`.

## Experimento da PoC LB

A PoC atual modela a razão de retrodifusão por uma sigmoide:

\[
LB(t)=b+\frac{L}{1+\exp[-k(t-t_0)]}
\]

O ponto `t_max` é estimado como o máximo de \(dLB/dt\), e o código calcula:

\[
t_{cut}=\beta\,t_{max}
\]

O projeto também possui uma variação de correção por proteína. Os cenários e a validação existentes são sintéticos: o gerador cria os perfis e a rotina de ajuste recupera seus parâmetros. Nos oito cenários salvos em `coalhada/output/validation_results.csv`, o \(R^2\) médio de ajuste é 0,9941 e o erro médio de \(t_0\) é 0,0408 min.

Esse \(R^2\) de 0,9941 demonstra que o ajuste sigmoidal recupera bem sinais produzidos pelo próprio modelo gerador. Ele não deve ser apresentado como validação em leite real, nem como desempenho de previsão de ponto ótimo de corte.

## Interpretação e recomendação

O resultado experimental permite usar uma hipótese inicial para o algoritmo:

\[
t_{candidate}=1{,}41\,t_{max}
\]

com uma faixa experimental de incerteza:

\[
t_{candidate}\in[1{,}27\,t_{max},\;1{,}62\,t_{max}]
\]

Exemplo: se um evento análogo ao pico de taxa é detectado em 18,0 min, a estimativa central é 25,4 min, com faixa de 22,9 a 29,2 min.

Enquanto não existir validação LB–reologia–corte, o resultado deve ser exposto pelo software como `predicted_firmness_time` ou `t_cut_candidate`, e não como `optimal_cut_time`. A janela atual de ±10% também deve ser identificada como regra operacional da PoC, não como intervalo validado por este dataset.

## Próximas etapas para validação real

1. Coletar curvas sincronizadas de LB(t) e \(G'(t)\) para testar se \(t_{max}^{LB}\) prediz `Time IE` ou outro evento reológico útil.
2. Registrar instante real de corte e desfechos de processo, como rendimento, umidade, sinérese e perdas no soro.
3. Estimar β por validação agrupada por animal, sem vazamento entre repetições, e relatar erro em dados não vistos.
4. Investigar a documentação e a codificação do bloco Alpine/intensivo/2022 antes de modelar não coagulação ou combinar estratos.
5. Após a validação, atualizar o algoritmo e a nomenclatura pública de acordo com o desfecho que tiver sido realmente medido.
