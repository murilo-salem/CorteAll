# Ponto de corte da coalhada: avaliação com os ensaios disponíveis

Atualização: [testes posteriores de alinhamento, interpolação, augmentation e Neural CDE](RELATORIO_CORTE_FOLLOWUP.md). A recomendação operacional abaixo permanece inalterada.

Nova rodada experimental: [busca de MAE subminuto com compromisso aos 17 min](RELATORIO_CORTE_SUBMINUTO.md). Seu artefato é separado e ainda não substitui esta referência operacional.

## Referência e pergunta

Foram avaliados os 15 cenários da aba `Agregado de dados` em `TestesReais09Setembro.xlsx` (858 leituras). A última leitura de cada série é o horário de corte **provisório**. O teste pergunta quanto um alerta emitido a partir das leituras anteriores difere desse horário. Os logs brutos foram auditados como fontes da mesma coleta, sem aumentar artificialmente o número de ensaios independentes.

O benchmark histórico retornava o horário ainda agendado quando a série terminava, mesmo que leituras futuras pudessem adiá-lo. Portanto, o MAE histórico de 1,19 min não é uma medida de alerta operacional confirmado. Nesta avaliação, um horário confirmado não pode ser revisto e seu relógio dispara mesmo sem nova leitura. Políticas que chegam ao fim sem confirmar horário são marcadas `unobservable`; seu MAE condicional é mostrado somente junto da cobertura.

## Método

- Entrada causal: cada previsão usa somente Blue e tempo até o instante corrente; a última leitura não entra nas entradas do ensaio de teste.
- Compromisso obrigatório até 15 min nas políticas principais. Foram comparados congelamentos aos 5, 10, 12,5 e 15 min, estabilidade de três previsões e duas confirmações de tempo restante. Políticas tardias sem prazo aparecem separadamente.
- Validação externa leave-one-ensaio-out. Em cada ensaio externo, a escolha de modelo e política usa três dobras internas agrupadas pelos outros ensaios.
- Busca de 50 configurações: relógio, Ridge com ablação de atributos e regularização, Huber, mediana, spline, árvores, boosting, SVR, kNN, fase sigmoidal, representação por partes, convoluções aleatórias de 24 e 64 filtros, DTW, processo gaussiano, MLP, eventos de subida/pico/platô/β, risco de corte e augmentations. Cada ensaio de treino recebe peso total igual; o controle de duplicação compara augmentations com a mesma amostragem de prefixos.
- CNN e GRU foram reavaliadas com alvo normalizado, escalonamento ajustado somente no treino, validação interna por ensaio, parada antecipada e reajuste com todos os ensaios de treino pelo número de épocas escolhido. Quatro arquiteturas passaram por seleção aninhada própria, sem participar da seleção principal.

## Resultados principais

| Procedimento | Cobertura | MAE | Mediana | Pior erro | Dentro de 1 min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relógio, mediana dos ensaios de treino, compromisso aos 15 min | 15/15 | 2,923 min | — | 9,250 min | — |
| Ridge anterior, compromisso fixo aos 15 min | 15/15 | **1,133 min** | 0,996 min | **2,643 min** | 8/15 |
| Seleção aninhada de modelo e política | 15/15 | 1,220 min | 1,122 min | 2,686 min | 6/15 |
| Seleção aninhada CNN/GRU, compromisso aos 15 min | 15/15 | 2,274 min | — | 7,547 min | — |

O Ridge fixo acertou 3/15 ensaios dentro de 0,5 min e 13/15 dentro de 2 min; apresentou viés médio de −0,156 min, com 9 alertas antecipados e 6 atrasados. Os maiores erros foram nos cenários 8 (2,643 min), 11 (2,573 min) e 7 (1,735 min). A seleção ampla foi 0,087 min pior em média e teve maior erro máximo. O intervalo bootstrap **descritivo** de 95% para a diferença de MAE (Ridge fixo menos seleção) foi de −0,267 a 0,039 min; há apenas 15 ensaios e a escolha do protocolo foi informada por análises anteriores dos mesmos dados.

O melhor ranking individual foi Ridge com atributos ópticos e compromisso aos 15 min: MAE de 1,124 min, mas pior erro de 2,686 min. Essa vantagem média de cerca de 0,009 min sobre o Ridge anterior é pequena e veio com pior caso maior. Assim, o artefato operacional mantém o Ridge anterior e fixa o alerta aos 15 min.

## O que os testes adicionais mostraram

- O tempo de decisão faz diferença. Entre os melhores modelos individuais, MAE aos 5, 10, 12,5 e 15 min foi respectivamente 1,835, 1,403, 1,243 e 1,124 min. A política fixa de 15 min foi a mais estável neste conjunto.
- Com a mesma amostragem, o Ridge sem augmentation obteve 1,135 min; duplicação idêntica, 1,136; amplitude, 1,146; escala temporal, 1,156; ruído correlacionado fixo, 1,248; ruído estimado apenas no treino, 1,434; perda de leituras, 1,170; mixup, 1,545. Nenhuma trouxe melhora convincente. Os valores são rankings individuais exploratórios.
- Mais atributos multiescala e filtragem de picos não melhoraram o compromisso de 15 min: Ridge multiescala 1,180 min; representação por partes 1,266 min; média exponencial causal 1,744 min; remoção causal com limiar 4, 1,713 min; limiar 7 não removeu pontos e repetiu o resultado bruto da sua configuração.
- Regras de eventos, GP, DTW, árvores, transformações convolucionais aleatórias e MLP não superaram o Ridge no protocolo de compromisso. A fase sigmoidal ficou perto em média (1,124 min), porém com pior erro de 3,150 min. A busca neural normalizada melhorou a otimização em relação ao estudo anterior, mas permaneceu pior na validação aninhada. Em três sementes exploratórias, a CNN de 16 filtros variou de 1,744 a 2,467 min de MAE, ainda acima do Ridge.
- A política Ridge tardia sem compromisso obrigatório parece precisa se forem avaliados só os alertas observáveis (MAE condicional 0,653 min), mas cobriu somente 9/15 ensaios. Os outros 6 não têm erro de alerta mensurável neste replay. O risco travado no primeiro positivo, com prazo aos 15 min, recaiu no relógio mediano (MAE 2,923 min); sem prazo, cobriu 14/15 e teve MAE condicional de 3,453 min.

## Auditoria dos dados

O agregado tem oito timestamps finais inferidos pela cadência: três no cenário 4 e cinco no 13. O pareamento exato da sequência Blue com os logs recuperou esses oito horários sem alterar o sinal; o MAE do Ridge fixo passou de 1,133 para 1,134 min. Os cenários 1, 21 e 22 não correspondem integralmente aos logs e continuam conforme curadoria do agregado. Há uma lacuna interna de 2 min no cenário 22; os atributos multiescala usam tempo real e não interpolam essa lacuna. Datas acidentais nos logs são convertidas apenas para auditoria quando a sequência Blue inteira se alinha; o workbook original não foi modificado.

## Uso e reprodução

```bash
python -m coalhada.analysis.real_cut_operational --hours 4
python -m coalhada.analysis.real_cut_raw_audit
python -m coalhada.analysis.real_cut_neural_check --nested
python -m coalhada.analysis.real_cut_neural_check --seeds
python -m unittest discover -s tests
```

O experimento operacional mantém cache por modelo e divisão, grava resultados depois de cada ensaio externo e pode ser retomado executando o mesmo comando. O artefato final é `coalhada/output/real_cut_operational_model.joblib`. Para leituras recebidas antes dos 15 min em um DataFrame `prefixo_antes_15` com colunas `time_min` e `blue`:

```python
import joblib
from coalhada.analysis.real_cut_operational import OperationalAlarmSession, predict_live

model = joblib.load("coalhada/output/real_cut_operational_model.joblib")
state = predict_live(prefixo_antes_15, model, clock_min=15.0)
print(state)  # observing, scheduled ou fired; alarm_min é fixo após o compromisso

session = OperationalAlarmSession(model)
for row in prefixo_antes_15.itertuples(index=False):
    session.ingest(row.time_min, row.blue)
state = session.advance_clock(15.0)  # chamar mesmo sem nova leitura
```

O relógio deve avançar até 15 min mesmo sem nova leitura. A sessão rejeita leituras atrasadas e mantém o horário confirmado. [Resumo gráfico](coalhada/output/real_cut_operational_summary.png), [trajetórias de previsão](coalhada/output/real_cut_operational_forecast_paths.png), [erros externos](coalhada/output/real_cut_operational_outer.csv), [ranking](coalhada/output/real_cut_operational_ranking.csv), [auditoria dos logs](coalhada/output/real_cut_raw_log_audit.csv) e [diagnóstico neural](coalhada/output/real_cut_neural_nested_outer.csv) permitem conferir o resultado.

## Limites da conclusão

A última leitura pode refletir o fim da coleta, não uma avaliação independente de firmeza da coalhada. Os 15 cenários são poucos e parte do protocolo foi refinada após observar os mesmos dados; portanto, os números descrevem desempenho interno neste conjunto, sem comprovar desempenho prospectivo. O artefato deve ser usado como estimativa experimental de horário, e os resultados históricos com horários pendentes não são diretamente comparáveis a esta avaliação.
