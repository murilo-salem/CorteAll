Tenho material suficiente. Vou explicar o "modelo principal" do repositório.
O "modelo principal" do repositório
O projeto é uma prova de conceito (PoC) para monitoramento óptico do corte da coalhada usando Light Backscatter (LB). O módulo central é coalhada/ e tem dois modelos que juntos formam o coração do sistema: o sigmoide e o cinético. Mas o "principal" — aquele usado para decidir o ponto de corte — é o sigmoide combinado com um fator β multiplicativo calibrado externamente.
1. Modelo Sigmoide (Payne & Castillo, 2007)
Em coalhada/models/sigmoid.py:
$$ LB(t) = b + \frac{L}{1 + \exp\!\left[-k\,(t - t_0)\right]} $$
- b ≈1.0 (razão LB basal).
- L = aumento característico por tipo de leite (cabra: 0,20 · vaca desnatada: 0,50 · queijo cottage: 2,60).
- k controla a inclinação da subida.
- t₀ é o ponto de inflexão (≈ t_max).
O ponto operativo t_max (máxima derivada) é estimado por spline (UnivariateSpline em coalhada/models/derivatives.py e models/sigmoid.py).
2. Modelo Cinético (Castillo et al., 2003)
Em coalhada/models/kinetic.py:
$$ LB(t) = 1 + (r_n-1)\,b_1\,[1-e^{-k_2 t}] + (r_n-1)\,(1-b_1)\,[1-e^{-k_1 t}] $$
- k₂ agrega micelas (2ª ordem); k₁ firma o gel (1ª ordem).
- Parâmetros tabelados em coalhada/config/parameters.py por temperatura (20–40 °C) e proteína (3–7 %).
- É usado para gerar dados sintéticos e como comparação; não é o decisor final de corte.
3. Decisor de corte (coalhada/analysis/cutting_point.py)
A regra do ponto de corte é:
$$ t_{cut} = \beta \cdot t_{max} \cdot (1 + \gamma \cdot \text{proteína\%}) $$
- β ∈ 1,15, 2,4 — fator empírico tabelado por cenário.
- γ = −0,05 — correção para proteína > 4 %.
- Janela operacional: t_cut ± 10%.
t_2min² (início da gelificação) e gelation_onset são extraídos da2ª derivada e da 1ª derivada normalizada.
4. Resultados### a) Ajuste nos dados sintéticos (PoC)
De coalhada/output/validation_results.csv — 8 cenários do dataset de referência:
Cenário	t₀ real (min)	t₀ ajustado
goat30 °C P3,5	40,75	40,69
goat 35 °C P6,0	36,11	36,19
cow_skim 30 °C P3,2	37,80	37,87
cow_skim 35 °C P3,2	35,10	35,13
cow_skim 25 °C P3,5	54,77	54,82
cottage 40 °C P4,0	33,95	33,95
cottage 35 °C P4,5	38,12	38,13
goat 25 °C P4,0	54,17	54,19
Médias: erro de t₀ = 0,041 min; R² = 0,9941.
b) Calibração experimental de β (Milk.xlsx)
O RELATORIO_DATASET_EXPERIMENTO.md mostra que o banco reológico (303 registros, Skopelos + Alpine) permite estimar T_G'=20Pa ≈ β · T_IE:
$$ \boxed{\beta = 1{,}4134,\; \text{MAE}=1{,}637\;\text{min},\;\text{RMSE}=2{,}340\;\text{min},\;R^2=0{,}8721} $$
Restringindo a Skopelos: β = 1,4176 (robusto). Faixa individual p5–p95: 1,274 – 1,618.
c) Comparação de modelos preditivos (tests/test_t20_neural_experiment.py, coalhada/output/t20_*)
Avaliação out-of-fold com GroupKFold por animal (171 animais, 225 amostras após QC):
Modelo	R² OOF
Regressão linear	0,8729
Regra 1,4134·T_IE	0,8717
MLP (16, 8)	0,8418
A rede neural não superou o baseline simples — a MLP teve R² 0,03 abaixo da regressão linear.
O que isso significa
- O "modelo" é uma sigmoide cujo único evento característico é t_max, convertido em tempo de corte por um multiplicador β.
- Sobre dados sintéticos ele é excelente (R² ≈ 0,99), porque foi ajustado para recuperar o próprio gerador.
- Sobre dados reológicos reais (Milk.xlsx), só a hipótese de β ≈ 1,41 é validada; a equivalência entre t_max^LB e Time IE ainda não foi testada.
- Modelos mais complexos (MLP) não ganharam da regressão linear neste tamanho de amostra — a relação T20 ≈ 1,41·T_IE é o baseline mais forte até agora.
Recomendação que o próprio relatório já faz: expor o resultado como predicted_firmness_time / t_cut_candidate, e não como optimal_cut_time, até que curvas sincronizadas LB × G'(t) sejam coletadas.
↑ 20.7k  ↓ 2.1k  cache 37.9k  2.4m  14 tok/s
Quais dados são utilizados como entrada do modelo.
O modelo principal (sigmoide) consome apenas uma série temporal univariada: LB(t) ao longo do tempo.
Entrada efetiva do modelo sigmoide
Olhando coalhada/main.py → CuttingPointAnalyzer.analyze(time, lb_ratio, ...):
- time: vetor1-D em minutos (gerado em numpy.linspace(0, 90, 900) no modo padrão).
- lb_ratio: vetor 1-D de mesma dimensão — razão de retrodifusão de luz (adimensional, em torno de 1,0 basal, podendo ir até ≈ 3,0 após o corte).
- Nada mais é obrigatório. beta, protein_correction, gamma e smoothing são hiperparâmetros, não dados.
O ajuste (scipy.optimize.curve_fit no pipeline de validação) busca quatro parâmetros da sigmoide (b, L, k, t₀) a partir dessa única série.
Onde esses dados vêm hoje
No estado atual do repositório, não há dados ópticos reais sendo lidos. As três fontes consumidas pelo pipeline são:
1. Dados sintéticos — coalhada/data/synthetic.py. Gera lb_ratio somando uma sigmoide (parâmetros tabelados em coalhada/config/parameters.py) com ruído gaussiano σ = 0,02. Os cenários padrão estão em create_default_scenarios(): 5 perfis (cabra 30 °C, vaca desnatada 35 °C, coalho cottage 40 °C, cabra 35 °C alta proteína, vaca 25 °C).
2. Dataset de referência sintético — coalhada/output/reference_dataset_data.csv, gerado por generate_reference_dataset.py (8 cenários baseados em Payne & Castillo). É a entrada de validate_with_reference.py.
3. Dataset experimental reológico — Milk.xlsx (303 registros, colunas Gelation time, Time IE, Time (G'=20Pa), IE, G'/G'' finais, raça, sistema, ano, ANIMAL_ID). Não é série temporal de LB; é usado em coalhada/analysis/t20_neural_experiment.py apenas para calibrar o multiplicador β ≈ 1,41 que alimenta a regra t_cut = β·t_max.
Resumo
O que entra	Formato	Onde é gerado/lido
time (min)	vetor 1-D	numpy.linspace(0, 90, 900) em SyntheticDataGenerator
lb_ratio	vetor 1-D, mesma forma	sigmoide + ruído σ=0,02 em SyntheticDataGenerator.generate; também reference_dataset_data.csv
Hiperparâmetros	escalares	coalhada/config/parameters.py e CuttingPointAnalyzer
Ponto importante já destacado no RELATORIO_DATASET_EXPERIMENTO.md: como o projeto ainda não consome séries reais de LB, o R² ≈ 0,99 da PoC mede apenas a recuperação do sinal pelo próprio gerador, não desempenho em leite real. Para validar de fato, faltam curvas sincronizadas LB(t) × G'(t).
↑ 1.6k  ↓ 731  cache 20.9k  20.1s  36 tok/s
Digamos que eu vá fazer um experimento real, usando reologia com lighbackscatter (o que usa o laser), que dados preciso coletar.
Boa pergunta. Para validar de verdade a equivalência t_max^LB ≈ Time IE e calibrar β com significado industrial, você precisa coletar séries temporais sincronizadas — não apenas resumos por amostra. Vou descrever o que falta hoje e o que precisa entrar no experimento.
O que falta hoje
O Milk.xlsx traz apenas parâmetros-resumo por registro:
Coluna atual	Uso possível
Gelation time (min)	proxy de início
Time IE (min)	instante do pico (d log G'/dt)_max
Time (G'=20Pa)(min)	desfecho de firmeza
IE, G'35 °C/48 min, G'', tan δ, viscosidade	contexto reológico
Raça, sistema, ano, ANIMAL_ID	agrupamento
Não há G'(t), G''(t) nem LB(t) cruas. Por isso o relatório não pôde testar se o pico da derivada óptica coincide com Time IE, nem se β=1,41 produz o melhor corte industrial.
Dados a coletar no experimento real
1. Séries temporais sincronizadas (essencial)
Para cada batelada, registrar na mesma linha do tempo (relógio comum, com carimbo de tempo):
- Reologia oscilatória — G'(t), G''(t), em pelo menos 1 Hz, em uma frequência fixa (ex.: 1 Hz, deformação na zona viscoelástica linear, tipicamente 0,01–1 %). Resolução temporal: ≤ 5 s por ponto, idealmente 1 s.
- Sinal óptico LB — LB(t) (razão de retrodifusão) na mesma cadence ou maior. Se houver mais de um sensor/canal (ex.: 850 nm vs 1300 nm), registrar todos.
- Sincronização — disparo conjunto dos dois sistemas no instante da adição do coalho (t=0). Registrar offset conhecido se os relógios não forem idênticos. Manter um canal de evento digital compartilhado é o mais robusto.
2. Variáveis de processo por batelada
Cada linha do dataset deve trazer:
- Tipo de coalho: enzima (quimosina, microbial, etc.), marca, lote, concentração e atividade (IMCU).
- Temperatura do leite: alvo e série medida (T(t)).
- Composição: proteína (%), gordura (%), lactose, sólidos totais, pH inicial.
- Tratamentos: CaCl₂, sal, maturação.
- Tipo de leite: vaca/cabra/ovino, desnatado/integral, lote, fornecedor, data da ordenha.
- Identificação: ANIMAL_ID quando aplicável (pool ou individual), BATelada_ID, raça, sistema de criação.
3. Desfechos de processo (alvo industrial)
Sem isso, β continua sem justificativa econômica:
- Instante real de corte registrado pelo operador.
- Rendimento: queijos/soro (massa, % recuperação).
- Umidade do queijo.
- Composição do soro: proteína perdida, gordura perdida.
- Sinérese observada e perda de finos.
- Qualidade: textura, funcionalidade (para queijos fundidos, por ex.).
4. Metadados operacionais
- Geometria do reômetro, gap, frequência, deformação.
- Posição e calibração do sensor de LB (caminho óptico, distância à amostra, alinhamento).
- Volume de amostra, geometria do vaso (especialmente se reômetro e sensor lerem volumes diferentes — daí a importância de sincronizar).
- Ruído de fundo (vibração, luz ambiente) e procedimentos de filtragem aplicados.
5. Controle de qualidade mínimo no pipeline
Aplicar os mesmos filtros já identificados no RELATORIO_DATASET_EXPERIMENTO.md:
- QC temporal: T_G'=20Pa ≥ RCT (no novo arranjo, t_cut^LB ≥ t_gelation^LB).
- Identificação do animal: linhas sem ANIMAL_ID confiável devem ser excluídas da validação agrupada por animal.
- Repetições: declarar se ANIMAL_ID é individual, pool ou tanque — isso muda o esquema de validação cruzada (independência das amostras).
Como isso destrava o β e o ponto de corte
Com séries sincronizadas você consegue calcular, para cada batelada:
1. t_max^LB = pico de dLB/dt (algoritmo já em coalhada/models/sigmoid.py).
2. Time IE = pico de (d log G'/dt).
3. T_G'=20Pa = instante em que a spline de G'(t) cruza 20 Pa.
4. Achar β empírico real: T_G'=20Pa = β · t_max^LB.
5. Verificar a hipótese atual: β ≈ 1,41 consistente? depende do tipo de leite? da concentração de coalho?
6. Verificar equivalência: t_max^LB ≈ Time IE? Se sim, a regra t_cut = β·t_max^LB herda a calibração reológica já feita.
7. Validar utilidade industrial: comparar t_cut^LB (β·t_max^LB) com t_cut_real e com desfechos (rendimento, umidade). Se β ótimo para rendimento diferir do ótimo para firmeza, isso precisa ser exposto ao operador.
Resumo em uma frase
Colete séries temporais sincronizadas LB(t) e G'(t)/G''(t), em alta cadência, com t=0 no instante da adição do coalho, mais covariáveis de processo (enzima, T, proteína, pH) e desfechos industriais (corte real, rendimento, umidade, soro) — só então a regra t_cut = β·t_max poderá ser calibrada e auditada em lei
