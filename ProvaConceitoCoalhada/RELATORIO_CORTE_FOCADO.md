# Diagnóstico focado dos maiores erros de corte

## Conclusão

Com os 15 ensaios existentes, **não houve melhora** sobre a regra experimental que confirma o alerta aos 17 min e o arredonda a 0,5 min. Ela mantém MAE de **0,903 min**, pior erro de **2,46 min** e 10/15 ensaios dentro de 1 min. Cinco hipóteses focadas — marcos da transição, histórico recente, combinação dos dois, perda absoluta e perda robusta — ficaram entre **1,025 e 1,297 min** de MAE. A escolha desses candidatos por validação interna agrupada ficou em **1,031 min**. Portanto, o artefato operacional anterior não foi substituído.

Os números continuam **exploratórios**: tanto a regra atual quanto estas hipóteses surgiram após estudar os mesmos 15 ensaios. A referência é a última leitura, não uma medição independente da firmeza ótima.

## O que os casos difíceis mostram

| Ensaio | Última leitura | Previsão atual | Erro assinado | Diagnóstico |
| --- | ---: | ---: | ---: | --- |
| 8 | 30,54 min | 28,5 min | −2,04 min | Previsão antecipada; prefixo aos 17 min muito semelhante ao do 11. |
| 11 | 25,54 min | 28,0 min | +2,46 min | Previsão tardia; prefixo aos 17 min muito semelhante ao do 8. |
| 21 | 19,54 min | 21,0 min | +1,46 min | Corte mais cedo do conjunto; subida recente de Blue nitidamente maior. |

O ensaio 8 é o vizinho mais próximo do 11, e vice-versa, nos atributos padronizados da regra atual, com distância descritiva de **0,318**; seus tempos de referência diferem em **5 min**. Aos 17 min, os dois têm subida acumulada de Blue de cerca de 15–16 unidades e marcos de 20/50/80% da subida separados por aproximadamente 0,5–1 min. O ganho de Blue nos cinco minutos anteriores é 0 no 8 e 1 no 11. No [gráfico dos prefixos](coalhada/output/real_cut_focused_difficult_cases.png), a subida posterior do 8 e a estabilização do 11 aparecem depois da linha de compromisso: não podem justificar uma previsão feita aos 17 min. Esses atributos não fornecem uma separação robusta. Isso **não prova** que os dois prefixos sejam indistinguíveis sob toda representação possível, mas explica por que corrigir um sem prejudicar o outro é difícil nesta amostra.

Os horários finais de 8 e 11 não foram inferidos: os respectivos sinais Blue têm correspondência completa e consistente com blocos dos logs brutos. Para o 21, não foi encontrada correspondência completa inequívoca; o horário usado continua sendo o da tabela agregada. A auditoria de logs está em [real_cut_raw_log_audit.csv](coalhada/output/real_cut_raw_log_audit.csv).

## Experimentos e controle de vazamento

Todos os resultados usam leave-one-ensaio-out, com o ensaio externo totalmente fora do treinamento. Os modelos recebem apenas prefixos das curvas; a última leitura é usada apenas como rótulo. O sinal é interpolado causalmente em grade de 0,5 min, e cada ensaio de treino tem o mesmo peso total. As alternativas mantêm o compromisso aos 17 min e a mesma grade final de 0,5 min, para isolar o efeito das características ou da perda. A escolha entre os seis candidatos usa três dobras internas agrupadas por ensaio.

| Candidato | MAE | Pior erro | Dentro de 1 min |
| --- | ---: | ---: | ---: |
| Regra atual, Ridge com 9 atributos | **0,903** | **2,46** | **10/15** |
| Perda robusta, mesmos atributos | 1,025 | 2,46 | 9/15 |
| Histórico de subida em janelas de 5/10 min | 1,031 | 2,54 | 9/15 |
| Marcos 20/50/80% mais histórico | 1,125 | 2,54 | 9/15 |
| Marcos 20/50/80% da subida | 1,125 | 2,96 | 9/15 |
| Regressão de quantil mediano/perda absoluta | 1,297 | 3,96 | 9/15 |
| Seleção interna entre os seis | 1,031 | 2,46 | 9/15 |

Nenhum candidato fixo melhora mais ensaios do que piora. O histórico recente não melhora nenhum dos 15; piora quatro. A perda robusta empata em 12 e piora três. A seleção interna melhora um ensaio, piora quatro e empata em dez. Os intervalos bootstrap pareados gerados são apenas **descritivos** e não corrigem a escolha retrospectiva dos métodos.

A regra atual é sensível ao horário de compromisso: MAE de **1,036 / 0,903 / 1,064 min** aos **16,5 / 17 / 17,5 min**. Nenhuma alternativa mostrou ganho estável nessas três decisões. A nova implementação reproduziu exatamente as 15 previsões anteriores do controle (diferença máxima **0,0 min**), antes de comparar as hipóteses.

## Interpretação e próximos limites

A maior oportunidade observada não parece ser trocar a arquitetura de regressão. A ambiguidade entre 8 e 11 indica que vale priorizar a **validade do rótulo** e a disponibilidade de sinais adicionais no mesmo ensaio, caso existam: a última leitura pode refletir uma decisão de parar a coleta que não está completamente codificada no canal Blue. Sem outra medição ou ensaios independentes, podemos continuar explorando representações, mas não transformar um ganho retrospectivo de poucos segundos em evidência confiável de desempenho futuro. O ensaio 21 também exige cuidado especial por estar apenas 2,54 min depois do compromisso de 17 min e não ter auditoria bruta inequívoca.

## Reprodução e artefatos

```bash
python -m coalhada.analysis.real_cut_focused
python -m unittest tests.test_real_cut_focused
```

Saídas: [diagnóstico por ensaio](coalhada/output/real_cut_focused_diagnostics.csv), [vizinhos](coalhada/output/real_cut_focused_neighbors.csv), [previsões por ensaio](coalhada/output/real_cut_focused_individual.csv), [ranking](coalhada/output/real_cut_focused_ranking.csv), [escolha interna](coalhada/output/real_cut_focused_selected.csv), [comparação pareada](coalhada/output/real_cut_focused_paired_summary.csv), [sensibilidade ao horário](coalhada/output/real_cut_focused_horizon_sensitivity.csv), [gráfico dos erros](coalhada/output/real_cut_focused_errors.png) e [gráfico dos prefixos difíceis](coalhada/output/real_cut_focused_difficult_cases.png).
