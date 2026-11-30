# Busca subminuto para o ponto de corte da coalhada

## Resultado direto

O objetivo de **MAE inferior a 1 minuto nesta planilha** foi atingido. A regra operacional mais simples é: interpolar causalmente as leituras Blue em uma grade de 0,5 min, ajustar Ridge aos prefixos dos ensaios de treino, usar apenas leituras anteriores a 17 min para prever o horário e arredondar o alerta à grade de 0,5 min. O relógio confirma o alerta aos 17 min mesmo sem receber outra leitura. Leituras posteriores não alteram o horário confirmado.

| Procedimento | MAE | Mediana | Pior erro | Ensaios com erro ≤1 min |
| --- | ---: | ---: | ---: | ---: |
| Ridge operacional anterior; alerta aos 15 min | 1,133 min | 0,996 min | 2,643 min | 8/15 |
| Interpolação linear; alerta aos 17 min, sem grade final | 0,972 min | — | 2,668 min | — |
| Interpolação linear; alerta aos 17 min, grade fixa de 0,5 min | **0,903 min** | 0,960 min | **2,460 min** | **10/15** |
| Escolha interna entre prazos 15/17 min e grades 0/0,25/0,5/1 min | 0,969 min | 0,790 min | 2,460 min | 9/15 |

Todos os números da tabela são leave-one-ensaio-out: o ensaio avaliado não entra no treinamento. Na linha com escolha interna, o prazo e o arredondamento são escolhidos por três dobras agrupadas entre os outros 14 ensaios. A cobertura das duas políticas subminuto é 15/15 neste conjunto. O ganho médio descritivo da regra fixa sobre o Ridge anterior é 0,230 min (13,8 segundos), com melhora em 11 ensaios e piora em 4.

**A ressalva é importante:** o prazo de 17 min, a família de interpolação e a grade de 0,5 min foram encontrados após várias análises dos mesmos 15 ensaios. Portanto, mesmo o resultado de seleção interna não é uma confirmação prospectiva de MAE subminuto. O bootstrap pareado descritivo de 95% para a redução média de erro é de 0,017 a 0,443 min para a regra fixa, mas esse intervalo **não** corrige a seleção retrospectiva; para a escolha interna é de −0,064 a 0,416 min. Não há garantia de erro menor que 1 minuto para cada ensaio: o pior erro observado ainda foi 2,46 min, nos cenários 8 e 11.

O intervalo bootstrap descritivo para o próprio MAE da regra fixa é de 0,572 a 1,264 min. Logo, mesmo no conjunto atual, a incerteza de amostragem cruza o limiar de 1 minuto.

## O que foi tentado nesta rodada

- Busca agrupada entre 148 configurações em quatro prazos (15, 16, 17 e 18 min): Ridge em todos os prefixos ou apenas prefixos locais, regressão funcional com componentes PLS, regressão kernel RBF, SVR e processos gaussianos. Cada ensaio externo ficou completamente fora do ajuste e da seleção interna.
- Comparação entre representação Blue original, interpolação linear causal e PCHIP causal. A interpolação linear a cada 0,5 min, sem acrescentar indicadores instáveis de lacuna, continuou superior neste conjunto.
- Alerta causal em duas etapas: previsão aos 17 min, revisão tardia somente se a primeira previsão não indicar corte antes da próxima decisão. Entre 12 políticas, a seleção interna ficou em 1,119 min de MAE; prazos tardios de 20–21 min perderam cobertura em um ensaio. Não superou a regra fixa.
- Quantização final do alerta em grades de 0,25, 0,5 e 1 min. A grade de 0,5 min, compatível com a cadência de leitura, reduziu o MAE exploratório da regra de 17 min de 0,972 para 0,903 min e também reduziu o pior erro.
- Calibração de resíduo por mediana, regressão linear, isotônica e encolhimento com previsões cruzadas do treino: nenhuma melhorou o MAE da regra de 17 min sem arredondamento. A isotônica foi especialmente instável com 14 ensaios de treino.

A busca livre entre as 148 configurações teve MAE externo de **1,441 min** e pior erro de **4,630 min**, maior que a escolha focada: com poucos ensaios, uma pequena vantagem interna de um modelo flexível pode provocar erro grande em um caso externo. Os melhores candidatos individuais KRR e processo gaussiano ficaram em 1,646 e 1,655 min; PLS em 1,247 min e SVR em 2,281 min. Os resultados completos estão no [ranking avançado](coalhada/output/real_cut_advanced_ranking.csv), [escolhas externas](coalhada/output/real_cut_advanced_outer.csv) e [ranking das políticas em duas etapas](coalhada/output/real_cut_adaptive_ranking.csv).

## Sensibilidade e significado do alvo

Ao substituir somente os oito timestamps finais inferidos pelos horários pareados de forma inequívoca nos logs, a regra fixa passou de 0,903 para 0,875 min de MAE. Isso não cria novos ensaios. Em contrapartida, o desempenho não é estável para mudanças pequenas no prazo: com a mesma grade de 0,5 min, 16,5 e 17,5 min resultaram em MAE de 1,036 e 1,064 min. A vantagem subminuto deve ser considerada estreita.

O alvo é a **última leitura medida**, conforme solicitado; ele não comprova, sozinho, o instante físico ótimo de firmeza da coalhada. Somente 10/15 ensaios da regra fixa ficaram a até um minuto dessa referência. Os ensaios 8 e 11 ainda erraram 2,04 e 2,46 min. Não há dados independentes suficientes para afirmar que qualquer regra terá MAE menor que 1 min em uma nova campanha.

O menor horário de referência nesta planilha é 19,54 min, portanto o compromisso aos 17 min antecedeu todos os cortes avaliados. Se um ensaio futuro puder cortar antes de 17 min, essa política não tem garantia de agir a tempo; ela deve ser reavaliada antes do uso nessa condição.

## Uso experimental e reprodução

O novo artefato foi salvo separadamente em `coalhada/output/real_cut_quantized_model.joblib`; o modelo operacional anterior não foi sobrescrito. Para uso experimental com um prefixo de leituras `time_min`, `blue`:

```python
import joblib
from coalhada.analysis.real_cut_quantized import predict_live_quantized

artifact = joblib.load("coalhada/output/real_cut_quantized_model.joblib")
state = predict_live_quantized(prefixo, artifact, clock_min=17.0)
print(state.alarm_min, state.status)
```

É necessário avançar o relógio até 17 min mesmo que não chegue uma nova leitura. O modelo ignora leituras a partir de 17 min ao calcular o alerta, e não altera o horário depois da confirmação.

```bash
python -m coalhada.analysis.real_cut_advanced
python -m coalhada.analysis.real_cut_adaptive
python -m coalhada.analysis.real_cut_quantized
python -m unittest discover -s tests
```

Ver também [gráfico comparativo](coalhada/output/real_cut_quantized_summary.png), [erros por ensaio](coalhada/output/real_cut_quantized_comparison.csv), [métricas e bootstrap](coalhada/output/real_cut_quantized_summary.csv), [previsões individuais](coalhada/output/real_cut_quantized_individual.csv) e [seleção interna](coalhada/output/real_cut_quantized_inner.csv).

Para visualizar a curva de cada coleta com ambos os horários, execute `python -m coalhada.analysis.real_cut_plot_collections`. O comando gera um [painel com as 15 coletas](coalhada/output/real_cut_all_collections_actual_vs_predicted.png), [um gráfico PNG por coleta](coalhada/output/real_cut_collection_plots/) e [uma tabela com erro assinado](coalhada/output/real_cut_all_collections_actual_vs_predicted.csv). Nos gráficos, a linha vermelha é a última leitura, a verde tracejada é a previsão leave-one-ensaio-out e a cinza marca o compromisso aos 17 min.
