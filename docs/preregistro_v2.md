# Pré-registro da v2: memorizar ruído e o início do overfitting em modelos de linguagem

*Versão 1, 23/12/2026. Para subir no OSF antes dos experimentos confirmatórios A, B, C e D. O código
que executa cada regra está no repositório (commit indicado no OSF); os nomes de funções abaixo são
desse commit.*

## 0. Contexto e o que já se sabe

A v1 (README, `results/`) mostrou, com 3 seeds e de forma exploratória, que canários de tokens
aleatórios vistos 1 vez por época são memorizados **depois** do melhor ponto de validação
(r = log10(t_mem / t_val) ≈ +0,43) e os vistos 4 ou 16 vezes, **antes** (r ≈ −0,29 e −0,65), com virada
perto de 2 cópias por época. Os canários eram ~0,06% dos tokens e t_val ficou em 8,75 épocas em todos
os runs. A v2 pergunta se o ruído **causa** o overfitting: muda-se a quantidade de ruído (A), tira-se o
ruído no meio do treino (B), e mede-se como o momento da memorização depende de dose, dados e tamanho
(C), com uma previsão fora da amostra (D) e um controle positivo (E).

**Pergunta:** memorizar dados sem padrão marca o início do overfitting em LMs?

## 1. Definições (iguais à v1, salvo o indicado)

- **Época**: uma passada pelos dados limpos (histórias + 8 biografias novas por pessoa de K). O
  ruído entra a mais: com fração ρ, os tokens de ruído por época são ρ/(1−ρ) vezes os limpos.
- **t_val**: UP₂ de Prechelt (1998) na perda de validação do TinyStories (faixas de 1 época,
  refinado pelas avaliações de 1/4 de época), `memgen.times.t_val_up2`. Censurado se não dispara.
- **t_mem de um nível de dose**: primeira avaliação com mais de 50% das sondas do nível memorizadas
  (`times.t_first_above`). Sonda memorizada: a geração gulosa reproduz os 16 tokens finais dado o BOS
  e os 16 primeiros (tokens aleatórios e histórias embaralhadas), ou o valor do atributo dado o texto
  exato do treino até ele (biografias de ruído). Sondas: os primeiros 1.000 documentos do nível (500
  pessoas nas biografias). Fantasmas: 1.000 documentos da mesma distribuição nunca treinados.
- **Tempo de memorização por exemplo**: primeira avaliação a partir da qual o exemplo é acertado em
  todas as seguintes; censurado no fim do orçamento (`analysis_v2.stable_times`).
- **Lacuna de overfitting G**: perda de validação no fim menos a mínima (nats por token).
- **r** = log10(t_mem / t_val); **ε** = log10 1,5; TOST pelo IC de 90% (equivalente: IC dentro de
  ±ε; diferente: IC todo fora; senão, inconclusivo).
- **Avaliação**: a cada 1/4 de época até a época 10, depois a cada época, dentro do treino e com os
  mesmos pesos que um checkpoint teria (`evaluate.PretrainEvaluator`).

## 2. Base comum

GPT-NeoX como na v1 (`model.SIZES`), AdamW (0,9; 0,95), aquecimento de 300 passos e LR constante,
batch de 128 × 512 tokens, bf16, sem regularização, TinyStories 5M, E = 8. **Seeds 2 a 6** em toda
condição confirmatória (0 e 1 são do piloto). Ruído como documentos no fluxo (sem janela própria),
conjuntos aninhados entre valores de ρ. O mundo de dados é o da v1 com subconjuntos de 40M e 80M e os
reservatórios de ruído (`configs/world.yaml`, manifesto com hashes).

## 3. Experimentos e hipóteses

### A. Fração de ruído (causal)
- **Desenho.** Modelo de 25M, LR 8e-4, 60 épocas. Tipo 1 (tokens aleatórios): ρ ∈ {0,3; 1; 3; 10;
  30}% × d ∈ {1, 4, 16}. Tipos 2 (histórias embaralhadas) e 3 (biografias com atributos sorteados):
  ρ ∈ {1; 10; 30}% × d ∈ {1, 16}. Mais 5 runs sem ruído. 140 runs.
- **A1 (primária, uma por tipo).** Modelo misto log10 t_val ~ ρ + (1 | seed), com os runs do tipo e
  os sem ruído (`analysis_v2.mixed_slope`). Estimativa: Δ30 = 0,3 × inclinação (mudança de log10 t_val
  em ρ = 30%). Decisão por TOST com ε: *equivalente* = "t_val não se move" (leitura ii, desacoplamento);
  *diferente* = "ρ move t_val" (leitura i, o ruído causa ou adianta o overfitting); senão,
  inconclusivo. Teste bilateral da inclinação ≠ 0 com correção de Holm entre os 3 tipos (α = 0,05).
- **A2.** Mesmo modelo para log10 da PPL mínima (descritivo, com IC).
- **A3.** Com ρ ≥ 10%: r médio por (tipo, ρ, d), TOST com ε. Pergunta: com muito ruído, t_val
  acompanha t_mem?
- **A4.** Cox por exemplo com log2 d e log10 ρ, erros robustos por run (descritivo). Previsão: mais
  cópias memorizam antes (HR por 2× doses > 1).
- **Previsões.** Não há direção pré-registrada para A1: as duas leituras são resultados. A v1 sugere
  que, em ρ pequeno, t_val não se move.

### B. Remoção contrafactual
- **Desenho.** Para tokens aleatórios com ρ ∈ {1, 10}% e d ∈ {1, 16}, os runs do A guardam o estado
  completo (pesos e otimizador) nas épocas 2, 4 e 8. Cada ramo parte desse estado, com o mesmo fluxo de
  dados limpos e **sem ruído** daí em diante, até a época 60. A origem é a continuação com ruído. 60 ramos.
- **B1 (primária, uma por condição, com remoção na época 4 ≈ 0,5 · t_val da v1).** Pareado por seed:
  log10(G sem ruído / G com ruído). TOST com ε: *equivalente* = "remover o ruído não muda a
  degradação" (memorizar o ruído não a causa); *diferente* = "muda". Holm entre as 4 condições no teste
  bilateral (α = 0,05).
- **Secundárias.** Remoção nas épocas 2 e 8; Δlog10 t_val e ΔPPL mínima pareados; esquecimento das
  sondas depois da remoção.

### C. Escada de tamanho e de dados
- **Piloto de LR (seeds 0 e 1, 5M, 30 épocas, ruído do C).** Por tamanho, 3 LRs em passos de 2×
  (`plan_v2.LR_GRID`). Regra da v1 com a média das 2 seeds: o maior LR cuja PPL mínima média fica a até
  2% da melhor (`plan_v2.rule_lr`). Se o escolhido estiver na borda da grade, isso é relatado.
- **Desenho.** Tamanhos 6M, 25M, 85M e 300M × dados 5M, 20M e 80M × seeds 2-6, 30 épocas. Ruído:
  tokens aleatórios, ρ = 1%, com 4 níveis de dose no mesmo run (d ∈ {1, 2, 4, 16}, mesmo número de
  documentos únicos por nível). 60 runs.
- **C1.** Lei de dose ajustada por AFT log-normal com censura, uma linha por (run, nível):
  log t_mem = c − α log d + β log N − γ log P + σ ε (`analysis_v2.fit_law`). Relatamos α, β e γ com
  IC de 95%. Previsões direcionais (da v1, exploratória): α > 0, β > 0, γ > 0.
- **C2.** d* observado por condição (descritivo) e o mapa de d* em (N, P).
- **Robustez.** O mesmo ajuste por exemplo (Weibull AFT), limiares de 30% e 70%, e o tempo em passos.

### D. Previsão fora da amostra
- Depois de todo o C, a tarefa `D_fit` ajusta a lei de dose e um modelo log-normal de t_val
  (log t_val = a + b log N + c log P), e prevê **d\*** (onde a mediana de t_mem(d) iguala a de t_val)
  para duas condições fora do ajuste: **25M com 40M tokens** e **150M com 20M tokens** (LR do 150M pela
  regra do piloto). Intervalo de 90% por bootstrap de runs dentro de cada condição do C (500 réplicas).
- As previsões são gravadas em `prereg/D_previsoes.json` com hash e **sobem no OSF antes** dos runs do D
  (a fila só os libera com `prereg/OSF_URL_D`).
- **D1.** Para cada condição: d* observado = o mesmo AFT log-normal só com log d nos 5 runs, igualado à
  mediana de t_val desses runs. *Confirmada* se o d* observado cair no intervalo de 90%. Critério
  secundário: |log2(d*_obs / d*_prev)| ≤ 1. Se t_val for censurado na maioria dos runs, a condição é
  declarada não testável.

### E. Controle positivo
- CIFAR-10 com 0, 20 e 40% de rótulos trocados (simétricos), ResNet-18 sem aumento de dados, SGD com LR
  constante, 100 épocas, seeds 2-6. t_val = avaliação com a maior acurácia de validação limpa (o ponto
  de parada usual em classificação, Arpit et al. 2017); t_mem = primeira avaliação com > 50% dos
  exemplos ruidosos previstos com o rótulo ruidoso. Sensibilidade: t_val pelo UP₂ na perda de
  validação (sem aumento de dados, a perda pode subir cedo por excesso de confiança, antes de o ruído
  ser memorizado).
- **E1.** r médio por nível de ruído, TOST com ε. Previsão: *equivalente* (memorizar o ruído coincide
  com o início do overfitting, Arpit et al. 2017). Junto com o grokking (r ≪ 0), fecha o diagnóstico
  nos dois lados.

### F. Modelos reais (exploratório)
Pythia (160M a 1,4B): tempo de memorização de sequências da Pile por número de duplicatas, e o expoente
α comparado ao do C. SFT real no desenho de Gekhman et al. (2024) com um modelo aberto de 0,5B. Sem
teste confirmatório.

- **Pythia** (`memgen.pythia_memo`, suíte atual, fp32): amostra caso-coorte de 53.687 sequências em 8
  faixas de duplicatas (contagem do sufixo de 32 tokens no Pile), com pesos 1/π; 24 checkpoints em escala
  log de 128 a 143.000 passos. t_mem = primeiro checkpoint a partir do qual a sequência fica memorizada
  (EM do sufixo). α vem de log t = c − α log d + σε (AFT log-normal, censura intervalar, erro-padrão
  sanduíche), sem e com covariáveis de previsibilidade (razão zlib, tokens únicos).
- **SFT real** (`memgen.real_sft`, Qwen2.5-0.5B base, EntityQuestions com as 12 relações de treino e os
  filtros de Gekhman): 2000 exemplos de SFT com 0, 25, 50 e 75% de Unknown (SliCK), 50 épocas, seeds 2 a
  6. t_val = maior EM no teste; t_mem = primeira avaliação com mais de 50% das Unknown de treino
  ajustadas. O LR (1e-5 ou 3e-5) sai de um piloto com a seed 0: o menor em que as Unknown passam de 50%
  dentro das 50 épocas.

## 4. Censura, exclusões e desvios

- Run divergente (perda não finita): excluído e relatado; não é substituído.
- Evento fora do orçamento: censurado. Nos resumos por run, fica fora da média e aparece como "> T";
  nos modelos de sobrevivência e no AFT entra como censura à direita. Sensibilidade: censurados com t = T.
- Um run interrompido pelo cluster retoma do estado salvo (mesmos dados, mesma batch); isso não é desvio.
- Qualquer mudança nestas regras depois do registro vai para uma seção de desvios, com data.

## 5. Sensibilidade (todas relatadas)

Limiar de t_mem de 30% e 70%; t_mem por exemplo (mediana) em vez do limiar; t_val como mínimo global;
ε ∈ {log10 1,25; log10 2}; tempo em passos do otimizador em vez de épocas; IC por bootstrap; censurados
com t = T; primeiro acerto em vez de memorização estável.

## 6. O que roda antes do registro (pilotos, seeds 0 e 1)

- P_A: os 3 tipos de ruído com (ρ, d) ∈ {(1%, 1), (1%, 16), (30%, 1)}, para conferir que o ruído é
  ajustável em 60 épocas. Não muda nenhuma regra acima.
- P_LR: o piloto de LR do C (inclui o 150M do D).
- E e F não são confirmatórios e podem rodar antes.

## 7. Comparações múltiplas

Famílias com Holm (α = 0,05): A1 (3 tipos) e B1 (4 condições). C1 tem uma direção por coeficiente;
D1 e E1 são decisões por intervalo e não usam p-valor.
