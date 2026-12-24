# Plano revisado: v2 com 4 H100

*Versão de 24/12/2026. Para a equipe do projeto. Parte do [plano main track](plano_main_track.md) e do
[pré-registro v2](preregistro_v2.md). Não muda nenhum teste registrado: muda a ordem, o calendário e os
critérios de venue.*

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

## 1. Pendências imediatas (até 26/12)

| # | Ação | Por quê |
|---|---|---|
| 1 | Conferir no cluster se `prereg/OSF_URL` existe e aponta para o registro de 23/12 | Sem ele, a fila não libera A, B e C. O arquivo não está no repositório |
| 2 | Rodar `slurm/dgx/bench.py 6M 25M 85M 150M 300M` numa H100 | Calibrar as estimativas da seção 3, que vêm da L40S e de contas de FLOPs |
| 3 | Quando o P_LR terminar, ler `shared/results/pilot/lr_por_tamanho.json` e conferir `na_borda` para cada tamanho | A tarefa `P_stage_C` cria o C e o D sozinha. Se o LR escolhido estiver na borda da grade, o pré-registro manda relatar (na v1, 8e-4 estava na borda) |
| 4 | Pôr na fila o SFT real: `plan_v2 extra F-main 1e-5` | O LR já foi escolhido (desvios, 24/12), mas a grade do F não entra sozinha na fila |
| 5 | Combinar quem sobe as previsões do D no OSF e grava `prereg/OSF_URL_D` | É um passo manual no meio das festas. Sem ele, o D fica parado |

## 2. Ordem de execução na fila

```
P_LR (em curso) ─► stage-C ─► C (300M/80M primeiro) ─► D_fit ─► OSF das previsões ─► D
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

## 4. Calendário com go/no-go em 5/jan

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

| Figura | Conteúdo | Fonte |
|---|---|---|
| 1 | Δt_val e PPL mínima em função de ρ, por tipo de ruído | A1, A2 |
| 2 | Curvas de validação com e sem ruído depois da remoção, nos LMs e no CIFAR | B1, E-B |
| 3 | Lei de dose: t_mem(d, N, P) e d* previsto contra observado | C1, D1 |
| 4 | Diagnóstico nos dois lados: grokking (r ≪ 0) e rótulos ruidosos | v1 H3, E |
| Apêndice | v1 completa (69 runs, testes extras), sensibilidade, Pythia, SFT real, desvios | |

O argumento depende de como os resultados se combinam:
- **A move t_val e o B detecta efeito:** o ruído causa o overfitting a partir de uma fração crítica. A fração
  crítica é o resultado central.
- **A não move t_val e o B não detecta efeito, com o E-B detectando no CIFAR:** desacoplamento em LMs, com o
  teste validado. É um resultado negativo forte.
- **O E-B também não detecta efeito:** o teste de remoção não tem poder para mostrar causa. O paper vira um
  estudo descritivo de dose e escala, e a venue deve ser o TMLR ou uma conferência menor.

## 6. Divisão sugerida

- **Pessoa 1 (infraestrutura do cluster):** fila, A, B e C rodando, bench, D_fit e o registro das previsões no OSF.
- **Pessoa 2 (literatura e escrita):** nota de novidade até 31/12, trabalhos relacionados, introdução e paper da
  v1 para o workshop.
- **Pessoa 3 (análise):** `analysis_v2`, sensibilidade, figuras, E-B e F.
- **Todos:** revisão cruzada do texto. Convidar um leitor externo com experiência em main track antes da
  submissão.

## 7. Riscos

| Risco | Mitigação |
|---|---|
| O OSF não foi registrado de fato | Pendência 1. Se faltar, registrar já. A, B e C só rodam depois |
| O 300M com 80M tokens passa de 8 h por run | Rodar primeiro. Se não couber, parar em 150M e compensar com o Pythia |
| Preempção ou falhas no cluster | O worker retoma do estado salvo. A margem de 30% está no orçamento |
| A nota de literatura encontra o mesmo teste já publicado | Reenquadrar como replicação com intervenção causal e lei de dose. A venue passa a ser o TMLR |
| Resultados ambíguos no A ou no B | Reportar como inconclusivos, sem garimpar análises. Seguir pela Trilha NeurIPS com o experimento de acompanhamento |
| A escrita apressada para o ICML | Só tentar se os 3 critérios passarem. Caso contrário, a Trilha NeurIPS é o padrão |
