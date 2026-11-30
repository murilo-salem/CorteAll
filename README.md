# Estação de ponto de corte da coalhada

O sistema opera na rede Wi-Fi criada pela ESP32-S3 N16R8. A placa mede RGB, guarda os lotes, calibra modelos e decide quando emitir o alerta. O computador Linux apresenta os gráficos e envia as ações do operador. O simulador usa o mesmo código de armazenamento, calibração e produção do firmware.

## Executar no Linux

Requer compilador C++17, CMake, Qt 6 Widgets e Qt 6 WebSockets. No Fedora, os pacotes de desenvolvimento são `qt6-qtbase-devel` e `qt6-qtwebsockets-devel`.

A interface usa componentes FluentQt em C++. O CMake baixa a versão fixada da biblioteca na primeira configuração. Depois da compilação, a execução do aplicativo e da estação local funciona sem internet.

```sh
cmake -S . -B build-desktop -DCMAKE_BUILD_TYPE=Release
cmake --build build-desktop -j
ctest --test-dir build-desktop --output-on-failure
./build-desktop/ponto
```

Para experimentar sem placa, rode em outro terminal:

```sh
./build-desktop/simulador /tmp/coalhada-bancada 60
```

No aplicativo, conecte a `ws://127.0.0.1:8080/ws` e informe `bancada` na aba Administração. O último argumento do simulador é a aceleração do relógio. Na primeira coleta, crie uma receita em Gerenciamento, selecione-a em Produção e coleta e clique em **Iniciar coleta** no instante de referência do processo. A coleta é cega. **Marcar corte agora** registra o corte observado. Um duplo clique no gráfico permite corrigir a anotação. Deixe a série continuar após o corte para avaliar atrasos. Exporte o lote em CSV com o arquivo JSON de anotações ao lado. Gerenciamento reproduz os CSVs localmente a até 120×.

## Montar e gravar a estação

O firmware foi compilado com ESP-IDF 5.4.2 para ESP32-S3 com flash de 16 MB e PSRAM octal. A partição de séries ocupa 12 MiB. Com o ambiente ESP-IDF ativado:

```sh
cd firmware
idf.py set-target esp32s3
idf.py menuconfig
idf.py build
idf.py -p /dev/ttyACM0 flash monitor
```

Em **Estacao de coalhada**, configure a senha da rede e a credencial administrativa. Se deixadas vazias, a placa gera credenciais na primeira inicialização, grava-as na NVS e as exibe uma vez no console de configuração. O Qt usa a rede **Coalhada-S3** e o endereço `ws://192.168.4.1/ws`. A porta de gravação depende da placa.

| TCS3200 | GPIO padrão |
|---|---|
| S0, S1 | 4, 5 |
| S2, S3 | 6, 7 |
| OUT | 8 |

Confira o esquema da placa e do módulo antes de energizar. Use terra comum, saída habilitada e níveis lógicos compatíveis com GPIO de 3,3 V. Ajuste os pinos no menuconfig se necessário. A aquisição usa escala de frequência de 20%, filtros vermelho, verde e azul em sequência e contagem de pulsos por hardware. Cada canal tem 20 ms de acomodação e aproximadamente 120 ms de medição. O resultado é frequência em Hz, com intervalo inicial de 1 s por tripla RGB. Em Administração, o intervalo pode ser ajustado entre 1 e 10 s fora de um lote. Contagem zero é registrada como falha. Registre iluminação, posição e referência física constantes nos ensaios de caracterização.

## Calibrar e liberar uma receita

1. Antes da coleta, informe temperatura em °C, concentração de coalho líquido em mL/L, tolerância bilateral em segundos, cobertura mínima e proporção mínima dentro da tolerância. O padrão de 20 s é uma meta experimental.
2. Colete produções independentes. Cada início de lote conta como um grupo. Reiniciar uma captura do mesmo material não gera outra produção independente. Planeje 20 lotes anotados. O mínimo computacional da validação é cinco. O catálogo usa uma assinatura óptica aos quatro minutos, portanto a calibração exige um prefixo válido até esse ponto e anterior ao corte.
3. Finalize o lote e peça **Calibrar receita selecionada**. A placa varre uma grade finita de relógio pela mediana, limiar de amplitude normalizada, inclinação com EWMA, CUSUM e Ridge sobre a variação suavizada do azul. A validação externa tem cinco divisões por lote e a seleção interna tem três. As assinaturas para similaridade usam apenas os lotes de treino da divisão. Receitas próximas em temperatura, concentração e sinal priorizam a ordem dos candidatos. A grade completa fornece a comparação com os demais candidatos.
4. Examine cobertura, acertos dentro da tolerância, MAE e pior erro. O JSON exportado inclui resultados por lote, parâmetros, revisões dos rótulos, tempo de calibração e pior latência medida do detector. Lotes sem anotação, interrompidos, com falhas de leitura ou com configuração física diferente ficam fora do ajuste. Falhas de alerta nos lotes avaliados contam contra a cobertura e a proporção de acertos.
5. Após gerar a versão, colete **ao menos um novo lote cego** e anote o corte. Em Administração, selecione a versão para liberar. A placa verifica validação agrupada, limites da receita, atualidade das anotações e todos os novos lotes cegos compatíveis. Uma liberação com poucos lotes é exploratória. Amplie o conjunto prospectivo para caracterizar o desempenho físico. Para restaurar uma versão anterior, use a mesma ação.
6. Em **Iniciar produção**, o lote fixa a versão ativa. O gráfico mostra previsão em branco, alerta em amarelo e corte observado em magenta. A placa mantém a aquisição e o relógio durante interrupções de Wi-Fi. O Qt busca as amostras faltantes na reconexão. Uma reinicialização marca o lote aberto como interrompido e recupera as amostras completas da flash.

O erro assinado em segundos é o instante do alerta menos o corte anotado. O percentual bilateral é 100 vezes o módulo desse erro dividido pela duração registrada da série. A cobertura e a fração dentro da janela incluem todos os lotes avaliados. O MAE e o pior erro se referem aos lotes com alerta. Um alerta após o encerramento da observação é uma falha de detecção. O painel acompanha o resultado dos lotes de produção anotados e indica quando a fração de acertos cai abaixo do limite da receita.

## Reproduzir a pesquisa

O executável C++ `replay_ridge` implementa as políticas históricas Blue de setembro para as escalas originais. A de 15 min usa a janela móvel de cinco amostras. A de 17 min usa interpolação causal e quantização a 30 s. O script extrai os parâmetros dos artefatos dos repositórios locais e compara os instantes do C++ com a referência Python. O Ridge calibrado a partir do TCS3200 é ajustado nos lotes da nova montagem.

```sh
cmake -S . -B build -DDESKTOP=OFF
cmake --build build -j
python tools/research.py ../PesquisaCoalhada18Nov ../PesquisaCoalhada18Nov7 build/research
```

Use o ambiente Python com as dependências dos repositórios de pesquisa. O diretório de saída contém as séries identificadas, um manifesto, a comparação por cenário de setembro e as métricas dos avaliadores originais de outubro e novembro. O exportador preserva o prefixo de 12 min usado pelo avaliador de outubro e identifica o fim de coleta provisório de setembro. As sete rodadas de novembro são um subconjunto das nove.

Na execução de referência, as **30 comparações** de setembro passaram com tolerância numérica de 0,000001 min. Os avaliadores históricos retornaram **0,125 min** em outubro e **5,484444444 / 2,644285714 min** nos conjuntos de nove e sete rodadas de novembro, respectivamente. Novembro atribui 60 min a um alerta ausente. Esses números descrevem protocolos distintos. A paridade de setembro compara inferência com os mesmos coeficientes, enquanto a precisão industrial precisa de avaliação prospectiva no sensor real.

## Interfaces e bancada

O WebSocket aceita objetos JSON. `status` retorna o lote ativo, catálogo e histórico. `read` recebe `lot` e `from` (sequência de base zero) e devolve até 64 linhas no formato [segundos desde o início, R, G, B]. Comandos de alteração usam um identificador `request` único, reutilizado em uma repetição do mesmo comando. `recipe`, `configure`, `archive`, `calibrate` e `release` exigem a credencial administrativa em `key`. `start`, `mark` e `stop` estão disponíveis ao operador na rede protegida. O armazenamento alterna duas revisões de metadados e registra amostras em arquivos por lote. O Qt exporta versões, métricas e séries para arquivamento.

O teste C++ passa por 20 lotes sintéticos de 30 min, um lote prospectivo, produção, recuperação após reinício e repetição de comando. Com o simulador em execução acelerada, `python tests/wifi.py` testa acesso administrativo, conexão, interrupção, leitura por sequência, anotação e encerramento. Esse teste precisa do pacote Python `websockets`.

Na bancada, verifique as três frequências com referências ópticas estáveis, a cadência real e a recuperação após queda da rede e da alimentação. Registre duração da calibração, pico de uso de memória, espaço livre e latência com 20 lotes reais. Compare o alerta a anotações independentes para cada receita e mantenha os erros antecipados, tardios e ausências no relatório.

## Testar offline com as coletas de outubro e novembro

Com `pandas` e `openpyxl` no ambiente Python, execute na raiz do projeto:

```sh
cmake -S . -B build -DDESKTOP=OFF
cmake --build build -j
python tools/offline.py \
  ../PesquisaCoalhada18Nov/30OutDados \
  ../PesquisaCoalhada18Nov/18NovDados \
  build/teste-offline
```

O script importa os oito logs de outubro e as nove abas de novembro. Usa os cortes anotados e a série válida até a última leitura RGB, inclusive após o corte quando há dados. Agrupa leituras com o mesmo instante pela média e registra no relatório quantas linhas faltaram ou foram consolidadas. O arquivo de setembro presente na pasta de outubro fica fora deste ensaio.

O executável `avaliar_offline` usa o catálogo, a calibração e a simulação causal do núcleo C++ da estação. Trata cada gravação como um lote e usa validação aninhada por campanha, com cinco divisões externas e três internas. O corte anotado do lote de teste serve para pontuar o alerta. O relatório inclui também o teste de transferência em cada direção, com treinamento em uma campanha e avaliação na outra. As duas campanhas podem ter condições experimentais distintas.

A saída contém `resultado.json`, `por-lote.csv` e os 17 CSVs individuais. No Qt, abra **Gerenciamento → Reproduzir CSV** e selecione um arquivo individual. Mantenha ao lado o seu arquivo `.csv.json`, que traz o alerta calculado fora da amostra e o corte anotado.

| Campanha | Alertas | Dentro de ±20 s | MAE |
|---|---:|---:|---:|
| Outubro | 8/8 | 0/8 | 188,5 s |
| Novembro | 9/9 | 4/9 | 234,1 s |

A meta aplicada é 100% de cobertura e pelo menos 90% dentro da janela, conforme os padrões da interface. Os resultados são do replay offline com séries históricas. A validação com a montagem física continua pendente.
