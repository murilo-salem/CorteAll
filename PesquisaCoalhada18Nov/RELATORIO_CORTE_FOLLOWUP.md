# Ensaios adicionais de arquitetura, augmentation e interpolação

## Pergunta e protocolo

O alvo continua sendo o instante da **última leitura** de cada um dos 15 cenários da aba `Agregado de dados` de `TestesReais09Setembro.xlsx` (858 leituras), tratado como substituto provisório do ponto de corte. Cada previsão é confirmada no relógio aos 15 minutos, usando somente leituras anteriores a esse instante e nunca a leitura final do ensaio de teste. O erro é a diferença absoluta, em minutos, entre o horário confirmado e a última leitura.

A avaliação principal deixa um ensaio inteiro de fora por vez (LOSO). Para a busca entre métodos, há três dobras internas agrupadas por ensaio. Augmentations são aplicadas exclusivamente aos ensaios de treino; o peso total de cada ensaio é igual, inclusive no controle de duplicação. Foram avaliados 28 candidatos/controles adicionais com o mesmo compromisso de 15 minutos. As redes CDE foram estudadas à parte, com duas larguras e três sementes. O Ridge operacional anterior é o controle reproduzido nesta rodada.

## Resultado: houve melhora?

| Método | Tipo de comparação | MAE | Pior erro |
| --- | --- | ---: | ---: |
| Ridge operacional anterior | Fixo, LOSO | **1,133 min** | **2,643 min** |
| Interpolação linear causal a cada 0,5 min, sem indicadores de lacuna | Candidato individual, LOSO exploratório | 1,042 min | 2,666 min |
| Interpolação PCHIP causal a cada 0,5 min, sem indicadores de lacuna | Candidato individual, LOSO exploratório | 1,080 min | 2,664 min |
| Seleção aninhada dos 28 candidatos/controles | Seleção dentro do treino, LOSO externo | 1,149 min | 2,666 min |

**Conclusão:** houve um ganho exploratório de 0,091 min (5,5 segundos; 8,0%) no MAE da interpolação linear fina, mas **não um ganho operacional confirmado**. O pior erro aumentou 0,024 min (1,4 segundo), e o procedimento que escolhe o método sem consultar o ensaio externo foi 0,016 min pior em MAE que o Ridge fixo. O intervalo bootstrap descritivo de 95% para a redução média de erro, com reamostragem pareada dos 15 ensaios, foi de −0,107 a 0,292 min; 8 ensaios melhoraram e 7 pioraram. Este intervalo não corrige o fato de que o método foi encontrado após olhar estes dados.

A melhoria da interpolação concentra-se nos cenários 22 e 14. Sem o cenário 22, a diferença média cai de 0,091 para 0,025 min; sem 14 e 22, a interpolação fica 0,010 min pior. O cenário 22 contém uma lacuna interna de aproximadamente 2 minutos. Isso sugere que regularizar a grade pode ajudar em lacunas, mas não estabelece uma regra generalizável com apenas 15 ensaios. Incluir `gap_min`, `max_gap_min` e contagem de observações na regressão piorou a interpolação linear de 0,5 min para MAE de 1,458 min e pior erro de 6,318 min; a variável de lacuna contribuiu para extrapolação em vez de robustez.

## Famílias testadas

| Família / melhor configuração | MAE individual | Pior erro | Leitura |
| --- | ---: | ---: | --- |
| Duas mudanças de inclinação, Ridge α=10 | 1,121 | 3,127 | Média próxima, extremo pior. |
| Detecção bayesiana de mudança, hazard 1/15, Ridge α=1 | 1,133 | 2,693 | Não melhora o controle. |
| Augmentation: perda de bloco | 1,138 | 2,791 | Sem ganho. |
| Augmentation: deriva de amplitude | 1,176 | 2,695 | Sem ganho. |
| Augmentation: deformação temporal local | 1,182 | 2,786 | Sem ganho. |
| Soft-DTW em protótipos de prefixo | 2,216 | 5,226 | Pior que regressão. |
| Soft-DTW com faixa de alinhamento limitada | 2,558 | 6,000 | Pior que regressão. |
| Alinhamento com deformação temporal local | 2,857 | 8,654 | Pior que regressão. |
| Neural CDE, melhor largura/semente exploratória | 1,740 | 4,765 | Pior que Ridge; instável entre sementes. |

Também foram testadas interpolação por retenção do último valor, linear e PCHIP, em grades de 0,5 e 1 minuto; versões com e sem indicadores de lacuna; uma mudança e duas mudanças de inclinação; duas taxas de mudança bayesiana; e controles sem augmentation e com duplicação exata. PCHIP e retenção em 0,5 min sem indicadores de lacuna chegaram respectivamente a 1,080 e 1,120 min de MAE. Grade de 1 minuto foi menos precisa; interpolação com indicadores explícitos de lacuna gerou erros extremos. Os rankings completos, inclusive alphas e ablações, estão no CSV.

A Neural CDE usa os incrementos reais de tempo e Blue, com controle linear por partes e integração Euler, sem inventar leituras intermediárias. Em LOSO fixo, duas larguras (8 e 16) e três sementes produziram MAE de 1,740 a 2,149 min, com pior erro de 4,765 a 5,866 min. A melhor combinação foi largura 16/semente 826; escolhê-la pelo desempenho externo seria otimista. Nenhuma das seis combinações superou o Ridge. A parada antecipada usa somente ensaios de treino e a rede é reajustada com todos esses ensaios pelo número de épocas escolhido.

## Decisão e limites

O artefato operacional **não foi substituído**. Permanece o Ridge existente com compromisso fixo aos 15 minutos, pois o ganho médio da variante de interpolação é pós-seleção, pequeno em amostra de 15 ensaios, acompanhado por pior erro máximo, e não se mantém na seleção aninhada. O rótulo ainda é a última leitura, que pode representar o encerramento administrativo da coleta e não um teste independente de firmeza. As séries de logs não foram contadas como ensaios adicionais.

## Reprodução

```bash
python -m coalhada.analysis.real_cut_followup
python -m coalhada.analysis.real_cut_cde_check --seeds
python -m unittest discover -s tests
```

Resultados: [ranking](coalhada/output/real_cut_followup_ranking.csv), [previsões por ensaio](coalhada/output/real_cut_followup_individual.csv), [seleção externa](coalhada/output/real_cut_followup_outer.csv), [escolhas internas](coalhada/output/real_cut_followup_inner.csv), [comparação pareada](coalhada/output/real_cut_followup_paired.csv), [resumo bootstrap](coalhada/output/real_cut_followup_paired_summary.csv), [gráfico](coalhada/output/real_cut_followup_summary.png), [sensibilidade da CDE](coalhada/output/real_cut_cde_seed_ranking.csv). O cache das divisões fica em `coalhada/output/real_cut_followup_cache/` e permite retomar a busca.
