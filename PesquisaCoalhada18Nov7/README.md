# Prova de Conceito: Monitoramento Óptico de Coagulação do Leite

## Descrição

Este projeto implementa uma prova de conceito para o monitoramento óptico da coagulação do leite utilizando sensores de retrodifusão de luz (Light Backscatter - LB). A metodologia é baseada no trabalho de **Payne & Castillo (2007)** e related dairy science literature.

O sistema analisa perfis de razão LB ao longo do tempo para determinar o momento ótimo de corte da coalhada, crucial para a produção de queijos.

---

## Instalação

### Requisitos

- Python 3.10+
- NumPy
- SciPy
- Matplotlib
- Pandas

### Instalação

```bash
pip install -r coalhada/requirements.txt
```

---

## Estrutura do Projeto

```
ProvaConceitoCoalhada/
├── coalhada/
│   ├── __init__.py
│   ├── main.py                      # Script principal de orquestração
│   ├── config/
│   │   ├── __init__.py
│   │   └── parameters.py             # Parâmetros cinéticos da literatura
│   ├── data/
│   │   ├── __init__.py
│   │   └── synthetic.py              # Gerador de dados sintéticos
│   ├── models/
│   │   ├── __init__.py
│   │   ├── sigmoid.py                # Modelo sigmoidal (Payne & Castillo)
│   │   ├── kinetic.py                # Modelo cinético (Castillo et al.)
│   │   └── derivatives.py            # Análise de derivadas
│   ├── analysis/
│   │   ├── __init__.py
│   │   └── cutting_point.py         # Análise do ponto de corte
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── plots.py                  # Funções de visualização
│   └── output/                       # Diretório de saída
│       ├── *.png                     # Gráficos gerados
│       └── *.csv                     # Dados de validação
├── run_etapa1_2.py                   # Scripts de execução
├── run_etapa3.py
├── run_experiment.py
├── generate_reference_dataset.py     # Gerador do dataset de referência
├── validate_with_reference.py        # Validação com dados de referência
├── test_imports.py
└── README.md
```

---

## Descrição dos Dados

### Tipos de Leite Suportados

| Tipo | Aumento LB | Aplicação |
|------|------------|-----------|
| `goat` | 0.20 | Leite de cabra |
| `cow_skim` | 0.50 | Leite de vaca desnatado |
| `cottage_cheese` | 2.60 | Produção de queijo cottage |

### Cenários Padrão

| Nome | Temperatura | Proteína | β (beta) |
|------|-------------|----------|----------|
| Leite de Cabra 30°C | 30°C | 3.5% | 1.5 |
| Leite de Vaca Desnatado 35°C | 35°C | 3.2% | 1.8 |
| Coalho (Queijo Cottage) 40°C | 40°C | 4.0% | 2.0 |
| Leite de Cabra 35°C Alta Proteína | 35°C | 6.0% | 1.3 |
| Leite de Vaca 25°C Baixa Temperatura | 25°C | 3.5% | 2.2 |

### Parâmetros Cinéticos Baseados na Literatura

**Efeito da Temperatura:**

| Temperatura (°C) | k₂ (s⁻¹) | k₁ (s⁻¹) | t₂ (s) | t₁ (s) | rn | b1 |
|-----------------|----------|----------|--------|--------|-----|-----|
| 20 | 0.00237 | 0.000263 | 1905 | 2942 | 1.67 | 58.6 |
| 25 | 0.00810 | 0.000324 | 885 | 2306 | 1.87 | 27.6 |
| 30 | 0.0310 | 0.000469 | 379 | 1531 | 2.08 | 14.4 |
| 35 | 0.100 | 0.000888 | 166 | 857 | 2.14 | 9.93 |
| 40 | 0.365 | 0.00172 | 77 | 492 | 2.13 | 6.82 |

**Efeito da Proteína:**

| Proteína (%) | k₂ (s⁻¹) | k₁ (s⁻¹) | t₂ (s) | t₁ (s) | rn | b1 |
|--------------|----------|----------|--------|--------|-----|-----|
| 3 | 0.201 | 0.000913 | 378 | 1277 | 1.79 | 17.3 |
| 5 | 0.073 | 0.000706 | 630 | 1718 | 2.04 | 25.7 |
| 7 | 0.030 | 0.000580 | 1040 | 1881 | 2.11 | 27.4 |

---

## Fórmulas e Modelos

### 1. Modelo Sigmoide

O perfil da razão LB durante a coagulação é modelado por uma função sigmoide:

```
LB(t) = b + L / (1 + exp(-k * (t - t₀)))
```

**Parâmetros:**
- `b`: Valor basal (típico ~1.0)
- `L`: Amplitude do aumento (varia com tipo de leite)
- `k`: Estepness (inclinação)
- `t₀`: Ponto médio (tempo de inflexão)

Este modelo é idêntico ao descrito em **Payne & Castillo (2007)** para descrever o perfil LB durante a coagulação enzimática do leite.

### 2. Modelo Cinético Mecanístico

Baseado em **Castillo et al. (2003)**, o modelo cinético considera duas reações simultâneas:

```
LB(t) = 1 + (rn - 1) * b1 * [1 - exp(-k₂*t)] + (rn - 1) * (1 - b1) * [1 - exp(-k₁*t)]
```

**Parâmetros:**
- `k₂`: Constante de taxa de agregação (2ª ordem em micelas)
- `k₁`: Constante de taxa de firmeza (1ª ordem)
- `rn`: Razão final LB (1 + aumento)
- `b1`: Fator de peso entre agregação e firmeza

### 3. Pontos de Análise

#### t_max (Tempo de Máxima Taxa de Variação)
```
t_max = argmax(dLB/dt)
```
Encontrado pelo ponto de inflexão da curva sigmoide (máxima da primeira derivada).

#### t_cut (Tempo de Corte)
```
t_cut = β * t_max
```
Onde β é um fator empírico (1.15 a 2.4) determinado experimentalmente.

**Correção por Proteína:**
```
t_cut_corrected = β * t_max * (1 + γ * proteína%)
```
Onde γ = -0.05 (fator de correção típico).

#### t_2min² (Início da Gelificação)
Encontrado pela segunda mudança de sinal da segunda derivada.

---

## Métodos

### 1. Geração de Dados Sintéticos

Os dados são gerados seguindo parâmetros da literatura:

```python
base_tmax = 30.0 * exp(-0.07 * (temperatura - 30)) / enzyme_conc
latent = uniform(10, 25)  # período latente em minutos
L_true = lb_increase  # baseado no tipo de leite
k_true = 0.12 + 0.01 * (40 - temperatura)
t0_true = latent + base_tmax * 0.9
```

Ruído gaussiano (σ = 0.02) é adicionado para simular variabilidade experimental.

### 2. Pré-processamento

Antes do ajuste, os dados podem ser suavizados por:
- **Savitzky-Golay filter**: janela=15, polinomio=3
- **Spline interpolation**: smoothing factor = 0.5
- **Gaussian filter**: σ = 3

### 3. Ajuste do Modelo Sigmoide

Utiliza `scipy.optimize.curve_fit` com até 20000 avaliações de função.

```python
p0 = [L0, k0, t0_estimate, b0]
popt, pcov = curve_fit(sigmoid_model, time, lb_ratio, p0=p0, maxfev=20000)
```

### 4. Análise de Derivadas

Splines Univariate são utilizadas para calcular derivadas:

```python
spline = UnivariateSpline(time, lb_ratio, s=smoothing)
d1 = spline.derivative(1)(time)  # 1ª derivada
d2 = spline.derivative(2)(time)  # 2ª derivada
```

### 5. Determinação do Ponto de Corte

O ponto de corte é determinado por:

1. Encontrar t_max (máximo da 1ª derivada)
2. Aplicar fator β para calcular t_cut
3. Aplicar correção de proteína se proteína > 4%

---

## Resultados

### Validação com Dataset de Referência

O modelo foi validado com 8 cenários do dataset de referência (baseado em Payne & Castillo):

| Cenario | t0_true | t0_fit | Erro (min) | R² |
|---------|---------|--------|------------|-----|
| goat_30C_P35 | 40.75 | 40.69 | 0.055 | 0.9871 |
| goat_35C_P60 | 36.11 | 36.19 | 0.086 | 0.9858 |
| cow_skim_30C_P32 | 37.80 | 37.87 | 0.066 | 0.9980 |
| cow_skim_35C_P32 | 35.10 | 35.13 | 0.034 | 0.9976 |
| cow_skim_25C_P35 | 54.77 | 54.82 | 0.052 | 0.9981 |
| cottage_cheese_40C | 33.95 | 33.95 | 0.001 | 0.9999 |
| cottage_cheese_35C | 38.12 | 38.13 | 0.012 | 0.9999 |
| goat_25C_P40 | 54.17 | 54.19 | 0.021 | 0.9865 |

**Métricas Globais:**
- **Erro médio t₀:** 0.0408 min
- **R² médio:** 0.9941

### Comparação com Modelo Cinético

O modelo sigmoidal e o modelo cinético produzem resultados consistentes para o tempo de corte, com diferenças tipicamente < 2 minutos para os cenários testados.

---

## Scripts de Execução

### Script Principal

```bash
python coalhada/main.py
```

Gera análise completa dos 5 cenários padrão com visualizações.

### Validação

```bash
python validate_with_reference.py
```

Valida o modelo contra o dataset de referência e gera gráficos comparativos.

### Experimento reológico com rede neural

```bash
python -m coalhada.analysis.t20_neural_experiment
```

Avalia a previsão de `Time (G'=20Pa)` com validação cruzada agrupada por animal. Os resultados fora de amostra, previsões e gráfico são salvos em `coalhada/output/t20_neural_*`.

### Ponto de corte a partir das séries reais de Blue

#### Interface local: Produção e Treino

```bash
python -m coalhada.app
```

A interface tem três telas: **Menu**, **Produção** (modo padrão) e **Treino**.
Na Produção, escolha o modelo geral histórico ou uma receita já calibrada,
carregue um CSV/ensaio de exemplo e clique em *Iniciar série*. As leituras
são consumidas em sequência, a curva é desenhada e o alerta é confirmado aos
17 min com a última leitura anterior a esse instante. Também é possível
registrar valores Blue manualmente em tempo real. Sem leitura suficiente, a
interface informa que não há previsão; ela não inventa dados.

O Treino começa com **Receita 1** vazia. *Nova receita* cria outra calibração
isolada. Ao adicionar um CSV, um ensaio da planilha ou uma captura manual,
o Ridge da receita selecionada é recalibrado automaticamente. O **último
instante da captura é o rótulo provisório do corte**. CSV deve conter
`time_min,blue` (também aceita `t(min),Blue`), tempos crescentes e corte após
17 min. Uma captura já permite calibrar tecnicamente, mas a interface a marca
como exploratória; capturas da mesma coleta não contam como ensaios
independentes. Receitas sem captura não podem ser escolhidas para iniciar
Produção. Os cenários da planilha são apenas exemplos históricos, não novos
ensaios independentes. O modelo geral não é atribuído à Receita 1.

Capturas e modelos são salvos em `~/.local/share/coalhada` (ou
`$XDG_DATA_HOME/coalhada`); use `--data-dir CAMINHO` para outro diretório.
O projeto ainda **não tem conector de hardware**: CSV e entrada manual são as
fontes disponíveis. A previsão é experimental, baseada na última leitura dos
ensaios históricos, e não substitui uma medição independente da firmeza da
coalhada. Para testar sem esperar o tempo real, use a velocidade de reprodução
`120×` e carregue um ensaio de exemplo.

**Avaliação operacional atual:** veja [RELATORIO_CORTE_OPERACIONAL.md](RELATORIO_CORTE_OPERACIONAL.md) e execute `python -m coalhada.analysis.real_cut_operational`. [Os testes adicionais de alinhamento, mudanças de fase, augmentation, interpolação e CDE](RELATORIO_CORTE_FOLLOWUP.md) não melhoraram a política com compromisso aos 15 min. Uma [nova busca experimental de MAE subminuto](RELATORIO_CORTE_SUBMINUTO.md) encontrou 0,903 min em validação por ensaio com compromisso aos 17 min e arredondamento para 0,5 min; o novo artefato foi salvo separadamente, pois a regra foi descoberta nos mesmos 15 ensaios e ainda requer validação independente. O benchmark abaixo é histórico: sua simulação podia devolver um horário ainda pendente ao encerrar as leituras, portanto o MAE de 1,19 min não representa um alerta operacional confirmado. O benchmark operacional fixa o horário até 15 min, usa relógio independente de novas leituras e registra políticas sem compromisso como não observáveis.

```bash
python -m coalhada.analysis.real_cut_benchmark
```

Lê `TestesReais09Setembro.xlsx` e usa a **última leitura de cada ensaio como rótulo provisório do corte**. Reproduz a chegada das leituras em ordem, sem disponibilizar a leitura final ao preditor. Cada técnica pode atualizar um alarme agendado até ele disparar; um alarme agendado para depois do fim do registro é contabilizado como atraso, não descartado. A métrica principal é o erro absoluto entre o instante do único alarme e o último instante medido.

O benchmark compara regras por relógio, início da subida, pico de inclinação, platô e β, além de Ridge, Huber, SVR, florestas, boosting e vizinhos por atributos/forma. A escolha da técnica para cada ensaio é feita por validação cruzada **aninhada por ensaio**: o ensaio externo não participa nem do ajuste nem da seleção. O ranking individual das técnicas é exploratório e não substitui essa estimativa aninhada. Os arquivos `coalhada/output/real_cut_benchmark_*.csv` e `.png` guardam previsões, seleção interna, ranking e análises de sensibilidade; a comparação de remoção causal de picos é exploratória e **não** entra na seleção aninhada. `coalhada/output/real_cut_model.joblib` contém o candidato final ajustado a todos os ensaios. Para um prefixo novo com colunas `time_min` e `blue`, carregar esse artefato e chamar `predict_cut_from_prefix(prefixo, artefato)`.

Os cenários 4 e 13 têm tempos finais inferidos pela cadência da planilha; as linhas de sensibilidade mostram resultados também sem esses cenários e sem o cenário 21. Essas exclusões são **subgrupos da validação já feita**, não novos ajustes. Como o último registro pode refletir o fim da coleta e não uma decisão física independente de corte, estes resultados avaliam primeiro a capacidade de reproduzir esse rótulo operacional; não comprovam o ponto ótimo de corte da coalhada.

### Benchmark estendido: forma, fase e redes neurais

```bash
# Para CNN e GRU, instalar a dependência opcional; em máquinas sem GPU, usar o índice CPU do PyTorch.
python -m pip install -r coalhada/requirements-neural.txt
python -m coalhada.analysis.real_cut_extended
```

O benchmark estendido compara o Ridge atual com processos gaussianos, ajuste de fase sigmoidal, kNN com alinhamento DTW, risco de corte no próximo intervalo, convoluções aleatórias com Ridge, MLP, CNN e GRU. Inclui augmentation moderada de amplitude, ruído correlacionado, perda de leituras e escala temporal; variantes sintéticas são criadas somente a partir de ensaios de treino, e a escala temporal modifica também o rótulo de corte. Mixup de ensaios completos é avaliado separadamente, sem entrar na seleção. A seleção usa ensaios externos deixados inteiramente de fora e três dobras internas agrupadas por ensaio. Resultados em `coalhada/output/real_cut_extended_*`; `real_cut_extended_decision.csv` indica qual modelo é recomendado e `real_cut_extended_model.joblib` contém **esse modelo recomendado**, utilizável por `predict_cut_from_prefix` do módulo estendido. Para omitir CNN/GRU (mas manter o MLP), use `--no-torch`.

O erro aninhado do benchmark estendido deve ser comparado ao Ridge reavaliado **nas mesmas divisões**, pois sua seleção interna difere da do benchmark original. Rankings individuais e efeitos de augmentation são exploratórios; cópias sintéticas não contam como novos ensaios independentes.

Na execução histórica, a seleção estendida teve MAE de 1,95 min e pior erro de 9,25 min, frente a 1,19 min e 3,21 min do Ridge anterior. Esses valores usam a simulação antiga com horários pendentes e servem somente para reproduzir aquele experimento. A avaliação operacional corrigida e a recomendação atual estão no relatório citado acima.

### Geração de Dataset de Referência

```bash
python generate_reference_dataset.py
```

Gera os arquivos `reference_dataset_data.csv` e `reference_dataset_metadata.csv`.

### Outros Scripts

- `run_etapa1_2.py`: Executa etapas 1 e 2 do experimento
- `run_etapa3.py`: Executa etapa 3 (validação)
- `run_experiment.py`: Executa experimento completo
- `test_imports.py`: Testa importações do módulo

---

## Referências

1. **Payne, F. A.; Castillo, A. M.** (2007). "Monitoring curd syneresis in cheese vats using a remote fiber-optic light-backscatter sensor". *Food Research International*.

2. **Castillo, A. M.; Payne, F. A.; Hicks, C. L.** (2003). "Modeling color and temperature changes during acidification of milk". *Food Research International*.

3. **Hicks, C. L.; et al.** (2001). "The fibre optic sensor technology for monitoring cheese making". *Journal of the Society of Dairy Technology*.

---

## Limitações e Considerações

1. **Dados Sintéticos**: Este projeto utiliza dados sintéticos para validação. Dados experimentais reais são necessários para validação completa.

2. **Parâmetros Fixos**: Os parâmetros cinéticos são tabelados e interpolados; condições específicas podem requerer recalibração.

3. **Faixa de Temperatura**: Os modelos são mais precisos entre 25-40°C.

4. **Correção de Proteína**: A correção por proteína (γ) é uma aproximação linear e pode não capturar todos os efeitos não-lineares.

---

## Licença

Este projeto é uma prova de conceito para fins de pesquisa e desenvolvimento.
