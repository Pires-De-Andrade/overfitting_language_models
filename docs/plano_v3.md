# Plano revisado: v2 com 4 H100

*Versão de 24/12/2026, com o estado da fila em 25/12 (seção 0.1). Para a equipe do projeto. Parte do
[plano main track](plano_main_track.md) e do [pré-registro v2](preregistro_v2.md). Não muda nenhum teste
registrado: muda a ordem, o calendário e os critérios de venue.*

## 0.1 Estado em 27/12/2026, 15h

Toda a fila terminou (794 tarefas), incluindo o F2, o Pythia 2.8B e 6.9B e o B-X. O 2.8B foi refeito porque o Hub
serve os pesos do modelo final em 17 checkpoints (ver desvios de 26/12).

| Etapa | Runs | Estado | Terminou em |
|---|---|---|---|
| Pilotos (P_A, P_LR) e piloto de LR estendido (PX) | 51 + 20 | Feitos | 24/12 11h (P), 25/12 0h (PX) |
| A | 140 | Feito | 24/12 5h |
| B | 60 ramos + 20 limpezas | Feito | 24/12 8h |
| C | 60 | Feito | 25/12 15h |
| D_fit | 1 | Feito: `prereg/D_previsoes.json` (texto do OSF em `prereg/osf_registro_D_en.txt`) | 25/12 15h |
| D | 10 | Feito (registrado no OSF em 25/12) | 26/12 0h |
| CX, W, FI, FL, FQ | 25 + 46 + 31 + 16 + 31 | Feitos | 26/12 2h |
| F2 (SmolLM2-1.7B) | 3 + 30 | Feito (LR 1e-5 pelo piloto) | 26/12 12h45 |
| FP (Pythia 2.8B e 6.9B) | 2 | Feito (2.8B refeito com os pesos certos) | 26/12 20h |
| B-X (remoção com 85M e com shuffled e bios) | 40 + 40 | Feito | 27/12 3h45 |
| E e E-B | 15 + 30 | Feitos | 24/12 12h30 |
| F (Pythia e SFT real) | 4 + 20 | Feitos | 24/12 19h |
| F-B (remoção no SFT real) | 45 | Feito | 25/12 16h |

Resultados até aqui (`analysis_v2 report`; detalhes em `results/v2/`):
- **A1:** t_val não se move com ρ = 30% em nenhum tipo de ruído. Tokens: Δlog10 t_val = −0,009 [−0,019; 0,002].
  A PPL mínima sobe ~6% com tokens e shuffled e não muda com bios.
- **B1:** remover o ruído não muda a degradação em nenhuma das 12 condições. O maior efeito é −0,028
  (cerca de 6%), longe de ε = log10 1,5 ≈ 0,176.
- **C:** lei de dose com α = 0,96 [0,88; 1,05], β = 0,12 e γ = 0,53 (ajuste final nos 60 runs). Previsões do D:
  d* = 5,38 [5,25; 5,53] em 25M com 40M tokens e 3,47 [3,41; 3,52] em 150M com 20M tokens. O d* observado cai com o tamanho do
  modelo: ≈ 4 a 5 em 25M e 85M e ≈ 1,8 a 2,8 em 300M. Com 6M e 80M tokens não sai d*.
- **E-B (primária, remoção na época 4):** com 40% de ruído, −0,251 [−0,261; −0,241], então detecta. Com 20%,
  −0,162 [−0,174; −0,151], uma queda de ~31% na perda que ainda cabe dentro de ε. A acurácia final no teste
  sobe ~19 pontos com 20% e ~32 com 40%.
- **F:** no SFT real, r = 0,43 a 0,50, e a queda nas Known do teste cresce com a fração de Unknown (7, 13 e 21
  pontos). No Pythia, α ≈ 0,96 a 1,21 (≈ 0,82 com covariáveis de previsibilidade).
- **F-B (completo, n = 5):** tirar as Unknown na época 2 recupera +5,1, +10,5 e +19,5 pontos de EM nas Known do
  teste (25%, 50% e 75% de Unknown), 92% a 102% do dano. Na época 1, 89% a 100%; na época 4, 82% a 85%. As medidas
  de perda do B1 e do E-B dão "equivalente" em todas as 9 condições: a perda não vê a recuperação. Controle da
  dose de Known (FBD, só tira as Unknown, sem completar a época): recupera 86% e 91% do dano (50% e 75%), e a
  diferença para o F-B (fill − drop) é +0,008 [−0,004; 0,021] e +0,002 [−0,003; 0,007]. A recuperação vem da
  remoção, não do reforço das Known; o F-B pode ser descrito como remoção.
- **D (pré-registrado):** critério primário não confirmado nas duas condições; o secundário (erro de no máximo 2×)
  passa nas duas. 25M com 40M tokens: d* observado 6,46 contra 5,38 previsto (erro de 1,2×). 150M com 20M tokens:
  2,22 contra 3,47 (erro de 1,6×). O intervalo de 90% só tinha a variação entre seeds do C (±2%), não o erro
  de extrapolar a lei; a lei acerta a direção e a ordem de grandeza.
- **CX:** com o LR do PX, o d* muda pouco em 4 de 5 condições (1,57 a 6,30 contra 1,83 a 4,95) e cai de 4,77
  para 2,84 em 85M com 5M tokens. O d* depende do LR em até ~1,7×; vai como limitação.
- **W (texto da web):** t_val não se move com 30% de ruído (equivalente); r = −0,35 e −0,43 (a memorização vem
  antes do ótimo de validação); remover o ruído não muda a degradação.
- **FI, FL e FQ:** o padrão do F se repete no modelo de chat (r 0,47 a 0,61), no Qwen 3B (r 0,46 a 0,52, n = 3)
  e no PopQA (r 0,46 a 0,67). Tirar as Unknown na época 2 recupera 92% a 94% do dano (FI), 104% a 118% (FL) e
  86% a 111% (FQ).
- **B-X (remoção no pré-treino com 85M e outros ruídos, exploratório):** os 8 testes dão "equivalente", como o B1.
  85M com tokens: −0,010, −0,005, −0,033 e −0,016 (ρ 1% e 10%, d 1 e 16). 25M com shuffled: −0,030 e −0,008; com
  bios: −0,009 e −0,009. O maior efeito (−0,033, G ~7% menor) fica longe de ε = 0,176. Remover o ruído não muda a
  degradação também em 85M e com os três tipos de ruído.
- **FP (Pythia 2.8B e 6.9B):** α = 0,92 [0,90; 0,94] e 0,88 [0,87; 0,89] (0,78 e 0,76 com previsibilidade). Na
  série completa, 160M a 6.9B, o α cai devagar com o tamanho: 1,21, 1,01, 0,96, 0,97, 0,92 e 0,88. A EM final
  bate com os escores oficiais em 86% a 93% das sequências, como esperado para o v1.
- **F2 (SmolLM2-1.7B, outra família):** o padrão do F se repete: r = 0,28, 0,36 e 0,46 (25%, 50% e 75% de
  Unknown) e queda nas Known do teste de 7, 13 e 16 pontos. Tirar as Unknown na época 2 recupera 78% e 84% do
  dano (+7,9 e +13,8 pontos).
- **Sensibilidades registradas (seção 5 do pré-registro; `results/v2/sensibilidade_v2.md`):** A1, B1, C (α e γ),
  D e A4 (dose) não mudam em nenhuma das 8. Mudam: A3 em 9 das 10 células com veredito (sobretudo com a mediana
  por exemplo, os limiares e ε; as sondas são esquecidas e reaprendidas ao longo do treino), β do C (limiar de
  30% e primeiro acerto), E1 em parte e o E-B com ε diferente. No paper, o r por célula do A3 vai como frágil.
- **PX:** em todos os tamanhos o melhor LR ficou 2× a 4× acima da grade. A PPL mínima é 1,2% a 3,0% menor
  que com o LR usado no C. Isso vai como limitação (ver [desvios_v2.md](desvios_v2.md)).

## 0.2 Execuções para a ACL (25/12/2026)

Em 25/12 a meta principal passou a ser a ACL 2027, que recebe artigos pelo ARR. Datas da ACL 2027: submissão
ao ARR até **4/jan/2027**, compromisso com a ACL até 15/mar e resposta em 7/mai (calendário na seção 4). Para um
revisor de ACL, os pontos fracos eram três: o controle positivo do teste de remoção só existia
no CIFAR, o pré-treino usa só TinyStories e o SFT real usa um só modelo. Entraram na fila quatro adições
exploratórias, todas registradas em [desvios_v2.md](desvios_v2.md) antes de qualquer resultado:

| Etapa | O que responde | Runs | Custo |
|---|---|---|---|
| F-B | O teste de remoção detecta causa num LM? As Unknown saem do SFT real a partir da época 1, 2 ou 4 (primária: 2) | 45 | ~8 min cada |
| CX | A lei de dose muda com o LR fora da borda da grade? 25M e 85M (5M e 20M tokens) e 300M (5M) com o melhor LR do PX | 25 | 8 a 120 min cada |
| W | A1, A3 e B1 valem com texto da web? O mesmo pré-treino com FineWeb-Edu no lugar do TinyStories | 35 + mundo | ~30 min cada |
| F2 | O F e o F-B valem em outra família? SmolLM2-1.7B, com o LR escolhido pela regra do piloto do F | 2 + 30 | ~30 min cada |
| FI | O F e o F-B valem num modelo de chat? Qwen2.5-0.5B-Instruct, LR do F | 1 + 30 | ~10 min cada |
| FL | E num modelo 6x maior da mesma família? Qwen2.5-3B, 3 frações e 3 seeds, LR do F | 1 + 15 | ~1 h cada |
| FQ | E com outro conjunto de perguntas? PopQA no lugar do EntityQuestions, mesmo modelo e LR do F | 1 + 30 | ~10 min cada |
| FP | O α do Pythia continua nos tamanhos maiores? Pythia 2.8B e 6.9B | 2 | ~5 h e ~12 h (download) |

Ordem na fila: D, F-B, W, CX e F2; depois FI, FL, FQ e FP (entraram em 25/12, à noite). Os prepares do F2, do FL e do FQ têm prioridade alta, para as cadeias longas começarem cedo. A fila é acompanhada a cada 5 minutos, e as falhas são
corrigidas na hora. O D foi registrado no OSF em 25/12 e entrou na fila na mesma hora.

## 0. O que muda em relação ao plano main track

1. **A computação deixou de ser o gargalo.** Com 4 H100 (2 jobs × 2 GPUs, o limite do cluster), todos os
   experimentos de A a F cabem em **~4 dias de GPU** (seção 3). O que limita agora é a literatura, a análise e a
   escrita.
2. **A literatura vem primeiro.** Antes de enquadrar o paper, é preciso confirmar que ninguém mediu a relação
   temporal entre memorização de ruído e ponto ótimo de validação com intervenção causal.
3. **O controle positivo ficou mais importante.** No Exp. E, r medido pela perda de validação deu 0,24 a 0,31, a
   mesma faixa dos LMs com d = 1. Então r sozinho não separa causa de coincidência, e o argumento causal depende
   do B e do E-B. O E-B é adicional e foi decidido depois de ver o E (ver [desvios_v2.md](desvios_v2.md)). O texto
   tem de dizer isso com todas as letras.
4. **A conta do Exp. A foi corrigida.** O plano main track estimava ~16 condições e 20 GPU-h. O pré-registro
   define 140 runs de 60 épocas.
5. **A v1 vai para um workshop não-arquival.** Assim ela não cria conflito de publicação prévia com a v2.
6. **O go/no-go do ICML passa a ter três critérios explícitos** (seção 4) e é antecipado para 5/jan.
7. **Atualização de 25/12: a meta principal passou a ser a ACL 2027.** O prazo do ARR (4/jan) vem antes do
   go/no-go de 5/jan, então a decisão foi antecipada para 30/12 (seção 4). O ARR não aceita o mesmo artigo em
   revisão em outra venue, então tentar a ACL em janeiro tira o ICML (22/jan). O NeurIPS continua como saída
   depois das revisões do ARR.

## 1. Pendências imediatas (até 26/12)

Estado em 25/12: 1 a 4 resolvidas; a 5 é a única que segura a fila.

| # | Ação | Por quê |
|---|---|---|
| 1 | Conferir no cluster se `prereg/OSF_URL` existe e aponta para o registro de 23/12 | Sem ele, a fila não libera A, B e C. O arquivo não está no repositório. **Feito:** o arquivo existe e A, B e C já rodaram |
| 2 | Rodar `slurm/dgx/bench.py 6M 25M 85M 150M 300M` numa H100 | Calibrar as estimativas da seção 3, que vêm da L40S e de contas de FLOPs. **Dispensado:** os tempos reais de todos os tamanhos estão na seção 3 |
| 3 | Quando o P_LR terminar, ler `shared/results/pilot/lr_por_tamanho.json` e conferir `na_borda` para cada tamanho | A tarefa `P_stage_C` cria o C e o D sozinha. Se o LR escolhido estiver na borda da grade, o pré-registro manda relatar (na v1, 8e-4 estava na borda). **Feito:** os 5 tamanhos ficaram na borda. O piloto estendido (PX, exploratório) mostrou o ótimo 2× a 4× acima, com PPL 1,2% a 3,0% menor |
| 4 | Pôr na fila o SFT real: `plan_v2 extra F-main 1e-5` | O LR já foi escolhido (desvios, 24/12), mas a grade do F não entra sozinha na fila. **Feito:** os 20 SFTs terminaram em 24/12 |
| 5 | Combinar quem sobe as previsões do D no OSF e grava `prereg/OSF_URL_D` | É um passo manual no meio das festas. Sem ele, o D fica parado. **Feito em 25/12:** registro no OSF e `prereg/OSF_URL_D` gravado. O `D_fit` gravou `prereg/D_previsoes.json` por volta das 14h40 de 25/12. Do upload ao fim do D são umas 5 a 8 h |

## 2. Ordem de execução na fila

Já executada até o D_fit (seção 0.1).

```
P_LR ─► stage-C ─► C (300M/80M primeiro) ─► D_fit ─► OSF das previsões ─► D
A ─► B (ramos nas épocas 2, 4 e 8)                               (em paralelo, prioridade acima do C)
E-B, F (Pythia e SFT real)                                       (preenchem as GPUs ociosas)
```

Os modelos pequenos dividem a GPU (até 3 tarefas por GPU, `MG_MAX_PER_GPU`), enquanto 150M e 300M rodam
sozinhos. O planejador já põe o C em ordem de custo, com os 300M de 80M tokens primeiro. Os ramos do B só rodam
no nó que guardou o estado da origem (o `/raid` é local).

## 3. Orçamento em H100

São estimativas a partir dos tempos medidos na L40S (~15 min por pré-treino de 25M com 5M tokens e 60 épocas) e
de FLOPs para os modelos grandes (~35% de utilização). **Confirmar com o bench (pendência 2).**

| Exp. | Runs | H100-h | Observação |
|---|---|---|---|
| Pilotos (P_A, P_LR) | ~40 | ~5 | Em curso |
| A | 140 | ~20–25 | Até ρ = 30%, o ruído soma até 43% de tokens |
| B | 60 ramos | ~7 | Ramos partem das épocas 2, 4 e 8 e vão até 60 |
| C | 60 | ~45–70 | Cerca de 2/3 do tempo é dos 5 runs de 300M com 80M tokens (~5–8 h cada) |
| D | 10 | ~5–8 | Depois de registrar as previsões no OSF |
| E e E-B | 15 + 30 ramos | ~5 | Os braços com ruído do E já terminaram. O E-B está na fila |
| F | Pythia (4 tamanhos × 24 checkpoints) + 20 SFTs | ~5–15 | No Pythia é uma passada sobre ~54 mil sequências de 64 tokens por checkpoint: o gargalo é baixar os checkpoints (dezenas de GB por tamanho) e o espaço no `/raid`, não a GPU |
| **Total** | | **~95–135** | **Com 30% de margem para falhas e repetições: ~125–175 H100-h** |

Isso dá **~30–45 h de relógio** com 4 GPUs. Contando fila, preempção e reexecuções, **~1 semana**. O tempo de
relógio do C fica preso aos 5 runs de 300M com 80M tokens (~4–6 h cada, sozinhos na GPU, em duas levas).

**Medido na H100 (25/12).** Da primeira tarefa (23/12, 17h40) ao fim do C (25/12, ~14h40) foram **~45 h de
relógio** com 4 GPUs, no limite de cima da estimativa. Tempos por run (até 3 tarefas dividindo a GPU nos
modelos pequenos, então são horas de tarefa, não de GPU):

| Run | Minutos por run |
|---|---|
| A (25M, 60 épocas) | 15 a 45 (cresce com ρ) |
| B (ramo) | 26 a 32 |
| C 6M / 25M, 5M a 80M tokens | 7 a 65 |
| C 85M, 5M / 20M / 80M tokens | 30 / 78 / 272 |
| C 300M, 5M / 20M / 80M tokens (sozinho na GPU) | 46 / 122 / 409 a 449 |
| E-B (ramo no CIFAR) | ~10 |
| SFT real (Qwen2.5-0.5B) | ~8 |
| Pythia 160m / 410m / 1b / 1.4b (um passo por checkpoint) | 26 / 42 / 102 / 148 |

## 4. Calendário

A seção 4.0 vale desde 25/12. As trilhas ICML e NeurIPS abaixo dela são o plano original de 24/12; a do ICML
saiu (o ARR não permite as duas submissões ao mesmo tempo) e a do NeurIPS virou saída depois do ARR.

### 4.0 Trilha ACL 2027 (meta desde 25/12)

| Data | Entrega |
|---|---|
| 25–26/dez | Subir as previsões do D no OSF e gravar `prereg/OSF_URL_D`. Na fila: F-B, W e CX terminam; o D roda (~8 h) |
| 26–28/dez | Nota de literatura (novidade). Relatório final de A, B, C, E, E-B, F-B e W. Figuras principais |
| 27–29/dez | Rascunho de método e resultados, a partir do README da v1 e do pré-registro. O F2 termina ou vai como "em andamento" para o apêndice |
| **30/dez** | **Go/no-go da ACL.** Os três critérios da semana 2, com duas mudanças: a nota de literatura tem de estar pronta, e o critério 3 também passa se o F-B detectar causa no SFT real. Se falhar, ficamos com o EMNLP 2027 (ARR de maio, a confirmar) ou com o NeurIPS |
| 31/dez–2/jan | Rascunho completo: 8 páginas, seção de Limitations (obrigatória), apêndice e o checklist de NLP responsável. Repositório anônimo |
| 3/jan | Revisão interna |
| **4/jan/2027** | **Submissão ao ARR** (horário AoE) |
| Fev–mar | Revisões e resposta dos autores, nas datas do ciclo de janeiro do ARR |
| **15/mar** | Compromisso com a ACL 2027, se as revisões forem boas. Se não, revisar e mandar ao próximo ciclo do ARR (EMNLP 2027) ou ao NeurIPS 2027 |
| 7/mai | Resposta da ACL |

Com 10 dias até o prazo, o gargalo é a escrita, não as GPUs. Se até 30/12 o rascunho de método e resultados
não estiver pronto, a recomendação é mirar o EMNLP 2027, com o mesmo pacote de experimentos.

### Plano original de 24/12: go/no-go em 5/jan

### Semana 1: 24–31/dez
- **Computação:** A e B (prontos até ~28/12), depois o C. O E-B e o F ocupam as GPUs que sobrarem.
- **Literatura:** busca sistemática (Carlini 2019/2023, Tirumala 2022, Hernandez 2022, Biderman 2023, Arpit 2017,
  Feldman 2020, Gekhman 2024, double descent em épocas). Até 31/12, uma nota de uma página: *alguém já testou
  t_mem contra t_val com intervenção?*
- **Contas:** OpenReview para todos os autores.

### Semana 2: 1–5/jan
- **Computação:** termina o C. O `D_fit` grava as previsões, que sobem no OSF; o D roda logo depois.
- **Análise:** `analysis_v2 report` com A, B e E-B.
- **5/jan, go/no-go do ICML.** Vale a tentativa se os três critérios passarem:
  1. a nota de literatura confirma a novidade;
  2. A1 ou B1 é conclusivo (equivalente ou diferente) para tokens aleatórios;
  3. o E-B mostra que o teste de remoção detecta causa (IC abaixo de −ε).

  **Prévia em 25/12** (o critério 1 é da literatura e não depende da fila):
  - Critério 2 passa. A1 com tokens é equivalente, com IC dentro de ±ε, e B1 é equivalente nas 12 condições.
  - Critério 3 passa só em parte. Com 40% de ruído, o IC fica abaixo de −ε. Com 20%, o efeito é de ~31% na
    perda e ~19 pontos de acurácia, mas o IC cai dentro de ε. A equipe precisa decidir antes de 5/jan se o
    critério vale com o braço de 40% ou exige os dois. A favor do argumento: o maior efeito do B1 nos LMs é
    ~6%, bem menor que os efeitos do E-B.

### Trilha ICML (só se os três critérios passarem)
| Data | Entrega |
|---|---|
| 6–13/jan | Figuras principais e rascunho de método e resultados. O D termina |
| **14/jan** | Resumo no OpenReview |
| 15–18/jan | Rascunho completo (8 páginas mais apêndice) |
| 19–20/jan | Revisão interna e leitura por alguém de fora que já publicou em main track |
| **22/jan** | Submissão |

### Trilha NeurIPS (padrão se algum critério falhar)
| Quando | Entrega |
|---|---|
| Jan 2027 | Fim de D e F. Análises de sensibilidade (seção 5 do pré-registro) |
| Jan – fev 2027 | Paper da v1 para um workshop não-arquival (os prazos dos workshops do ICLR 2027 costumam ser no começo de fevereiro; conferir). Esse texto serve de base para introdução, trabalhos relacionados e método |
| Fev 2027 | Experimento de acompanhamento, se o A ou o B pedir. Exemplo: ρ mais fino perto da fração crítica. Vai como exploratório |
| Mar – abr 2027 | Escrita do paper principal |
| Início de mai 2027 | Revisão interna e leitura externa |
| **Meados de mai 2027** | Submissão ao NeurIPS 2027 (conferir a data quando sair) |

Se o paper for ao ICML e voltar rejeitado (resposta por volta do começo de maio), as revisões entram na versão
do NeurIPS. Confirmar que a resposta do ICML sai antes do prazo do NeurIPS: as duas submissões não podem correr
ao mesmo tempo.

### Plano B
TMLR, que avalia se as conclusões são corretas e bem sustentadas (bom encaixe para um estudo pré-registrado), ou
ICLR 2028 (fim de setembro, pelo histórico).

## 5. Estrutura do paper principal

Formato da ACL (artigo longo): 8 páginas de conteúdo, referências sem limite, seção de Limitations obrigatória
(fora das 8 páginas), apêndice e o checklist de NLP responsável. Para a ACL, o enquadramento fica em linguagem:
memorização de fatos (biografias e perguntas do EntityQuestions), texto da web (W) e SFT real em dois modelos
(F e F2), com o pré-treino controlado como o laboratório que permite intervir.

| Figura | Conteúdo | Fonte |
|---|---|---|
| 1 | Δt_val e PPL mínima em função de ρ, por tipo de ruído, no TinyStories e no texto da web | A1, A2, W |
| 2 | O teste de remoção: sem efeito no pré-treino (B1, W), com efeito onde o ruído faz mal (F-B no SFT real e E-B no CIFAR) | B1, W, F-B, E-B |
| 3 | Lei de dose: t_mem(d, N, P) e d* previsto contra observado | C1, D1 |
| 4 | Diagnóstico nos dois lados: grokking (r ≪ 0) e rótulos ruidosos | v1 H3, E |
| Apêndice | v1 completa (69 runs, testes extras), sensibilidade, Pythia, F2, CX e PX, desvios | |

O argumento depende de como os resultados se combinam:
- **A move t_val e o B detecta efeito:** o ruído causa o overfitting a partir de uma fração crítica. A fração
  crítica é o resultado central.
- **A não move t_val e o B não detecta efeito, com o E-B detectando no CIFAR:** desacoplamento em LMs, com o
  teste validado. É um resultado negativo forte.
- **A não move t_val, o B não detecta efeito e o F-B detecta no SFT real:** o mesmo, agora com o teste validado
  dentro de um LM. É a versão mais forte para a ACL.
- **O E-B também não detecta efeito:** o teste de remoção não tem poder para mostrar causa. O paper vira um
  estudo descritivo de dose e escala, e a venue deve ser o TMLR ou uma conferência menor.

## 6. Divisão sugerida

- **Pessoa 1 (infraestrutura do cluster):** fila, A, B e C rodando, bench, D_fit e o registro das previsões no OSF.
- **Pessoa 2 (literatura e escrita):** nota de novidade até 28/12 (era 31/12; mudou com o prazo do ARR),
  trabalhos relacionados, introdução e paper da v1 para o workshop.
- **Pessoa 3 (análise):** `analysis_v2`, sensibilidade, figuras, E-B e F.
- **Todos:** revisão cruzada do texto. Convidar um leitor externo com experiência em main track antes da
  submissão.

## 7. Riscos

| Risco | Mitigação |
|---|---|
| O OSF não foi registrado de fato | Pendência 1. Se faltar, registrar já. A, B e C só rodam depois |
| O 300M com 80M tokens passa de 8 h por run | Não aconteceu: 6,8 a 7,5 h por run |
| Preempção ou falhas no cluster | O worker retoma do estado salvo. A margem de 30% está no orçamento |
| A nota de literatura encontra o mesmo teste já publicado | Reenquadrar como replicação com intervenção causal e lei de dose. A venue passa a ser o TMLR |
| Resultados ambíguos no A ou no B | Reportar como inconclusivos, sem garimpar análises. Seguir pela Trilha NeurIPS com o experimento de acompanhamento |
| O LR do C ficou na borda da grade (PX: ótimo 2× a 4× acima, PPL 1,2% a 3,0% menor) | Relatar como limitação. O CX testa a lei de dose com o LR melhor, como exploratório |
| Cota de disco do nó (500 GB): em 25/12, 442 GB usados, 421 GB deles na pasta rl, de outro projeto | F-B e F2 sem estado intermediário (só na preempção). Acompanhar o uso a cada verificação da fila |
| A escrita apressada para o ICML | Só tentar se os 3 critérios passarem. Caso contrário, a Trilha NeurIPS é o padrão |
| Prazo do ARR em 10 dias (4/jan) | Congelar os experimentos em 29/12; o que não terminar vai para o apêndice ou fica fora. Go/no-go em 30/12, com o EMNLP 2027 como saída |
| Revisor de ACL vê o trabalho como pouco ligado a linguagem | Enquadrar pela memorização de fatos e pelo SFT real; W, F2 e Pythia mostram que o resultado não depende do TinyStories |
| Intervalo de 90% do D muito estreito (só incerteza dos parâmetros) | A regra registrada fica. Relatar também o critério secundário (erro de no máximo 2×) |
