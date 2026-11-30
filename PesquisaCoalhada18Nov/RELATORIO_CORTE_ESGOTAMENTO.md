# Exploração limitada dos ensaios reais: decisões tardias e atualização online

## Resultado

Não houve melhora com o protocolo predefinido. A regra experimental fixa aos **17 min** mantém o menor MAE (**0,903 min**), pior erro de **2,46 min** e **10/15** ensaios com erro de até 1 min. O primeiro compromisso mais tardio, **17,5 min**, obteve 1,064 min; a melhor política online obteve 1,120 min. A escolha entre candidatos feita somente nos ensaios de treino obteve **1,103 min**, pior erro de 2,50 min e 8/15 dentro de 1 min. Todos tiveram alerta agendado e cobertura 15/15 nesta planilha. Nenhum modelo existente foi substituído.

O controle de 17 min foi reproduzido **exatamente** nos 15 ensaios, antes dos novos testes (maior diferença entre horários previstos: 0,0 min). Os números são retrospectivos: essas famílias de métodos e o horário de 17 min já foram influenciados por esta planilha.

| Política | MAE (min) | Pior erro (min) | ≤ 1 min |
| --- | ---: | ---: | ---: |
| Fixa aos 17 min | **0,903** | **2,46** | **10/15** |
| Fixa aos 17,5 ou 18 min | 1,064 | 2,54 | 7/15 e 9/15 |
| Fixa aos 18,5 ou 19 min | 1,125 | 2,54 e 2,96 | 9/15 |
| Fixa aos 19,5 min | 1,264 | 2,54 | 8/15 |
| Atualização que apenas antecipa | 1,169 | 2,54 | 7/15 |
| Atualização limitada a 0,5 min/leitura | 1,120 | 2,96 | 8/15 |
| Atualização após duas previsões concordantes | 1,120 | 2,96 | 8/15 |
| Escolha interna agrupada | 1,103 | 2,50 | 8/15 |

O compromisso aos 19,5 min antecede o corte registrado mais cedo (ensaio 21, 19,54 min) por apenas **0,04 min**. Assim, mesmo se seu MAE fosse bom, dependeria demais da precisão do relógio e da ausência de cortes mais cedo em novas coletas.

## Como os alertas online foram simulados

Todos começam com o alerta calculado e agendado aos 17 min. Leituras posteriores só podem alterar um alerta **ainda não disparado**; o relógio dispara o horário vigente mesmo sem nova leitura. A política limitada pode antecipar ou adiar no máximo 0,5 min por leitura; a de concordância só revisa quando duas previsões consecutivas diferem em até 1 min. O último valor Blue e a informação de que o fluxo terminou ficam excluídos de todas as decisões. Se o relógio disparar depois do horário de referência, o atraso entra integralmente no erro; não há descarte de ensaios difíceis.

No ensaio 8, a revisão limitada reduziu o erro de **2,04 para 1,54 min**, mas elevou o do 11 de **2,46 para 2,96 min** e o do 21 de **1,46 para 2,46 min**. Esse conflito explica por que a melhora local não reduziu o MAE geral. A seleção interna preferiu a regra fixa aos 17 min em 12 dos 15 ensaios externos, mas suas exceções pioraram o resultado agregado.

Os [caminhos das previsões](coalhada/output/real_cut_exhaustion_difficult_paths.png) esclarecem a limitação: para o 8, o modelo continua prevendo aproximadamente 28–29 min mesmo com leituras posteriores aos 17 min, abaixo dos 30,54 min registrados; para o 11, continua perto de 28 min, acima dos 25,54 min; para o 21, permanece acima dos 19,54 min. Portanto, esperar por mais Blue sem mudar a relação aprendida entre curva e rótulo não resolve automaticamente esses casos.

## Auditoria e estabilidade

A aba agregada contém Blue e colunas de derivadas de Blue; a aba de normalização contém transformações do próprio Blue, não outro sensor independente. Essas colunas prontas não foram usadas, pois poderiam incorporar leituras posteriores; todos os atributos foram recalculados causalmente. Os logs brutos recuperam oito horários inferidos nos ensaios 4 e 13. Os cortes de 8 e 11 têm correspondência Blue completa nos logs; 21 não tem pareamento bruto completo inequívoco.

Na variante que troca apenas horários inferidos por logs inequívocos, o MAE da regra fixa fica em **0,875 min**, contra **1,070** aos 17,5 min e **1,126** na melhor revisão online. Remover uma leitura não final próxima de 16,5 min leva a regra fixa a **1,031 min**. Duas perturbações sintéticas independentes de até ±0,05 min nos horários não finais levam-na a **1,097 e 1,125 min**. Isso mostra sensibilidade à temporização, mas as perturbações são testes de estresse, não novas coletas nem estimativas de erro futuro. Nenhuma alternativa venceu de modo consistente nesses cenários.

As comparações pareadas, influência de cada ensaio e intervalos bootstrap são **descritivos**; não corrigem a seleção retrospectiva após todas as análises anteriores. O conjunto tem 15 ensaios independentes, não 858, para fins de validação.

## Reprodução

```bash
python -m coalhada.analysis.real_cut_exhaustion --time-budget-min 240
python -m unittest discover -s tests
```

O limite de 240 min é um **teto**, não uma espera obrigatória: a rodada termina quando conclui a lista. Saídas: [ranking](coalhada/output/real_cut_exhaustion_ranking.csv), [previsões por ensaio](coalhada/output/real_cut_exhaustion_individual.csv), [seleção interna](coalhada/output/real_cut_exhaustion_selected.csv), [comparação pareada](coalhada/output/real_cut_exhaustion_paired.csv), [influência](coalhada/output/real_cut_exhaustion_influence.csv), [sensibilidade](coalhada/output/real_cut_exhaustion_robustness.csv), [auditoria](coalhada/output/real_cut_exhaustion_data_quality.csv), [inventário das colunas](coalhada/output/real_cut_exhaustion_input_inventory.csv), [caminhos das previsões](coalhada/output/real_cut_exhaustion_forecast_paths.csv), [gráfico-resumo](coalhada/output/real_cut_exhaustion_summary.png) e [gráfico dos casos difíceis](coalhada/output/real_cut_exhaustion_difficult_paths.png).
