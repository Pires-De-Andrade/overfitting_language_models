# Desvios e adições depois do registro (v2)

O pré-registro (docs/preregistro_v2.md) foi registrado no OSF em 23/12/2026, no commit 6bdc5e7. Toda
mudança posterior no desenho, na análise ou na execução entra aqui, com data, antes de ver o resultado
que ela afeta.

| Data | Tipo | O que mudou | Efeito nos testes registrados |
|---|---|---|---|
| 24/12/2026 | Execução | A reserva de memória das tarefas P_LR_85M_lr0.001 (seeds 0 e 1) subiu de 24 para 32 GB. Elas tinham falhado por falta de memória com três tarefas na mesma GPU e rodaram de novo do início | Nenhum: mesmos argumentos e mesmo código |
| 24/12/2026 | Aplicação de regra registrada | LR do SFT real (Exp. F): 1e-5. É o menor LR do piloto com mais de 50% das Unknown ajustadas em 50 épocas (no piloto, 100%) | Nenhum: é a regra registrada |
| 24/12/2026 | Adição exploratória | Teste de remoção no controle positivo (E-B), descrito abaixo | Nenhum: não muda nenhum teste registrado e é reportado à parte, como adicional |
| 24/12/2026 | Aplicação de regra registrada | LR do C pela regra do piloto: 6M 2,8e-3; 25M 1,6e-3; 85M 1e-3; 150M 1e-3; 300M 8e-4. Nos cinco tamanhos o escolhido é o maior LR da grade, e a PPL mínima média ainda caía de 2 a 3% a cada vez que o LR dobrava | Nenhum: é a regra registrada, que prevê relatar a escolha na borda |
| 24/12/2026 | Adição exploratória | Piloto de LR estendido (`plan_v2 extra P-LRx`): 2× e 4× o maior LR da grade em cada tamanho, seeds 0 e 1, mesmo desenho do piloto registrado (20 runs). Mede quão longe do ótimo ficou o LR escolhido; vai para o relatório como "P, LR acima da grade" | Nenhum: o C continua com o LR da regra registrada |
| 24/12/2026 | Execução | A reserva de memória das tarefas do 85M no C subiu de 24 para 32 GB (também em `plan_v2.MEM_GB`), antes de qualquer run do 85M no C, pelo mesmo motivo da linha das P_LR | Nenhum: mesmos argumentos e mesmo código |
| 25/12/2026 | Correção de análise | No F (SFT real), o run do piloto (50% Unknown, lr 1e-5, seed 0) grava no mesmo diretório da grade e entrava na conta dos 50% (n = 6). A análise passou a usar só as seeds 2 a 6, como manda o pré-registro (0 e 1 são do piloto). r com 50% de Unknown: 0,440 [0,330; 0,551] para 0,489 [0,424; 0,555]; o veredito não muda | Corrige a análise para o que foi registrado |
| 25/12/2026 | Adição exploratória | C com o melhor LR do piloto estendido (`plan_v2 extra C-LRx`, etapa CX): 25M e 85M com 5M e 20M tokens e 300M com 5M tokens, seeds 2 a 6, LRs 6,4e-3, 4e-3 e 1,6e-3. Mede se t_val, a PPL mínima e o d* mudam quando o LR sai da borda da grade. Prioridade abaixo do D | Nenhum: o C e o ajuste da lei de dose continuam com o LR da regra registrada |
| 25/12/2026 | Adição exploratória | Teste de remoção no SFT real (F-B), descrito abaixo | Nenhum: não muda nenhum teste registrado e é reportado à parte, como adicional |
| 25/12/2026 | Adição exploratória | Réplica com texto da web (Exp. W): o mesmo pré-treino de 25M, com 5M tokens, E = 8, LR 8e-4, 60 épocas, seeds 2 a 6 e tokenizador de 4.096 tokens, mas com documentos do FineWeb-Edu no lugar do TinyStories (`configs/world_web.yaml`). Condições: limpo; ruído de tokens com ρ = 10% e 30%, d = 1 e 16; ramos sem ruído na época 4 a partir de ρ = 10% (35 runs). Mesmas análises e regras do A1, A2, A3 e B1 | Nenhum: não muda nenhum teste registrado e é reportado à parte |
| 25/12/2026 | Adição exploratória | SFT real com um segundo modelo, de outra família (F2): SmolLM2-1.7B (base, arquitetura Llama, Apache 2.0), com o mesmo desenho do F. O LR sai de um piloto (seed 0, 50% de Unknown, 1e-5 e 3e-5) pela regra registrada do F: o menor LR com mais de 50% das Unknown ajustadas em 50 épocas. Depois: a grade do F (4 frações, seeds 2 a 6) e ramos do F-B com k = 2 nas frações de 50% e 75% (`plan_v2 extra F2` e `F2-main <lr>`) | Nenhum: não muda nenhum teste registrado e é reportado à parte |
| 25/12/2026 | Adição exploratória | SFT real com a versão de chat do modelo do F (FI): Qwen2.5-0.5B-Instruct, mesmo desenho do F (4 frações, seeds 2 a 6) e ramos do F-B com k = 2 em 50% e 75% (`plan_v2 extra FI`). Usa o prompt "Q:/A:" do F, sem o template de chat, para isolar o efeito do ajuste de instrução | Nenhum: não muda nenhum teste registrado e é reportado à parte |
| 25/12/2026 | Adição exploratória | SFT real com um modelo 6x maior da mesma família (FL): Qwen2.5-3B, frações 0%, 50% e 75%, seeds 2 a 4, e ramos do F-B com k = 2 em 50% e 75% (`plan_v2 extra FL`). Menos seeds e frações por custo (~1 h por run) | Nenhum: não muda nenhum teste registrado e é reportado à parte |
| 25/12/2026 | Adição exploratória | SFT real com outro conjunto de perguntas (FQ): PopQA (Mallen et al. 2023) no lugar do EntityQuestions, com o modelo e o LR do F, 4 frações, seeds 2 a 6 e ramos do F-B com k = 2 em 50% e 75% (`plan_v2 extra FQ`). Como o PopQA tem um split só, treino, dev e teste saem do sujeito (20% teste, 15% dev). Filtros: sem resposta, mais de uma linha por (sujeito, relação), perguntas iguais para sujeitos homônimos e relações com menos de 400 perguntas. O acerto vale com qualquer alias da resposta, como no PopQA original. O tamanho do SFT é o maior múltiplo de 100 que cabe nos dados, até 2.000 (`--n-train 0`), regra fixada antes do prepare | Nenhum: não muda nenhum teste registrado e é reportado à parte |
| 25/12/2026 | Adição exploratória | Controle do F-B (FBD). No F-B, depois da época k cada época é completada com Known até o mesmo número de passos, então o ramo recebe mais Known que o run original. Pela literatura (KnownPatch, Findings ACL 2026: acrescentar Known no fim já reduz o dano), parte da recuperação pode vir desse reforço. O FBD só tira as Unknown: cada época passa uma vez pelas Known (`real_sft --clean-mode drop`), com a mesma dose de Known por época do run original. 50% e 75% de Unknown, k = 2, seeds 2 a 6 (`plan_v2 extra F-BD`). Medidas: as do F-B contra o F e Δ EM nas Known do teste no fim, fill − drop, pareado por seed. Decidido pela nota de literatura, antes de qualquer run do FBD | Nenhum: o F-B segue como está; o texto passa a descrever o F-B como "trocar Unknown por Known" se o FBD recuperar bem menos |
| 25/12/2026 | Decisão de LR | FI e FL rodam sem piloto, com o LR do F (1e-5). A regra do F (o menor LR da grade com mais de 50% das Unknown ajustadas em 50 épocas) é conferida nos runs de 50% da própria grade: se a maioria deles não passar, a grade é refeita com 3e-5 e isso é registrado aqui | Nenhum: aplica a regra registrada do F sem o run de piloto |
| 25/12/2026 | Adição exploratória | Pythia 2.8B e 6.9B (FP), com o mesmo procedimento dos tamanhos 160M a 1.4B do F (`plan_v2 extra F-pythia-big`) | Nenhum: amplia a faixa de tamanhos do α exploratório |
| 25/12/2026 | Análise exploratória pós-hoc | Com o F-B parcial (11 de 45 ramos), remover as Unknown recupera de 76 a 100% da perda nas Known, mas a medida do B1 (G na perda do teste) não acompanha esse efeito. Por isso entrou no relatório o B1 numa medida de conhecimento: Δ cloze das biografias de K retidas no fim (`analysis_v2.exp_B_knowledge`). Decidida depois de ver esses resultados, e declarada como pós-hoc | Nenhum: o B1 registrado não muda |
| 26/12/2026 | Correção de dados | Pythia 2.8B (FP): no Hub, os ramos step128 a step21000, step26000 e step61000 do pythia-2.8b trazem no `pytorch_model.bin` (e no `model.safetensors`) os pesos do modelo final, com o mesmo hash LFS; o download preferia esse arquivo, e 17 dos 24 checkpoints mediram o modelo final (EM e perda idênticas às do step143000). Nos passos 128 a 21000 os pesos certos estão nos safetensors em partes do mesmo ramo; 26000 e 61000 não têm pesos próprios em nenhum arquivo e foram trocados pelo passo disponível mais próximo com pesos próprios (25000 e 60000). Agora o download escolhe o conjunto de pesos pelo hash LFS, recusa cópias do modelo final e registra a troca em `run.json` (`substituicoes`). Os 17 checkpoints foram movidos para `runs/v2/F_descartados/` e refeitos; os outros tamanhos (160M a 1.4B e 6.9B) não têm o problema (varredura de todos os passos usados) | Nenhum teste registrado. O α do 2.8B do relatório de 26/12 (3,1) é inválido e sai do relatório até o run ser refeito |
| 26/12/2026 | Decisão de LR | F2 (SmolLM2-1.7B): pela regra registrada (o menor LR da grade com mais de 50% das Unknown ajustadas em 50% de Unknown), o piloto escolheu 1e-5 (ajustadas 100%; r 0,27). A grade principal roda em 1e-5. A reserva de memória das tarefas do F2 na fila caiu de 40 para 34 GB (uso real ~32 GB), só para caberem duas por GPU | Nenhum |
| 26/12/2026 | Decisão de LR | FI e FL: a regra do F vale nos runs de 50% de Unknown com 1e-5 (FI 5 de 5 e FL 3 de 3 com mais de 50% das Unknown ajustadas, nenhum censurado). As grades ficam em 1e-5, sem rodar 3e-5 | Nenhum |
| 26/12/2026 | Definição de análise | Sensibilidade "t_mem por exemplo (mediana)" (seção 5): o t_mem do nível passa a ser a mediana dos tempos de memorização estável das sondas (`analysis_v2.stable_times`). Com tempos discretos e censura, é a primeira avaliação em que mais da metade das sondas já está memorizada de vez, o mesmo "mais de 50%" do limiar; censurado se isso não acontece no orçamento. Entra no A3, C1, D1 e E1 (no E, as sondas são os exemplos com rótulo trocado). Uma sonda acertada só na última avaliação conta como estável ali; o relatório mostra quantos runs ficam com t_mem na última avaliação | Nenhum: só a sensibilidade (`memgen.analysis_sens`, results/v2/sensibilidade_v2.md) |
| 26/12/2026 | Definição de análise | Sensibilidade "primeiro acerto em vez de memorização estável": onde a primária usa o tempo por exemplo (Cox do A4 e Weibull por exemplo, a robustez registrada do C), o tempo de cada sonda passa a ser o primeiro acerto, e quem nunca acerta fica censurado no fim. O t_mem do nível (A3, C1, D1, E1) não usa tempo por exemplo; nele, a sensibilidade é a mediana dos primeiros acertos (a primeira avaliação em que mais da metade das sondas já acertou ao menos uma vez) | Nenhum: só a sensibilidade |
| 26/12/2026 | Definição de análise | Sensibilidade "t_val como mínimo global" no E: a primária do E já usa o máximo global da acurácia de validação, sem UP₂. A sensibilidade usa o mínimo global da perda de validação (`times.t_val_min`), ao lado do UP₂ na perda, que é a sensibilidade registrada do E | Nenhum: só a sensibilidade |
| 26/12/2026 | Definição de análise | Sensibilidade "IC por bootstrap" (percentil). Nas médias (A3, B1, E1 e o E-B), reamostra os runs ou os pares por seed (`analysis.bootstrap_ci`, 10.000 réplicas, como na v1). No A1, reamostra os runs dentro de cada célula (tipo, ρ, d), inclusive a dos sem ruído, e reajusta o modelo misto (1.000 réplicas, IC 90%). No C1, reamostra os runs dentro de cada condição (N, P), como o bootstrap do D, e reajusta a lei de dose (500 réplicas, IC 95%). Não se aplica ao D1 (o intervalo previsto já é por bootstrap) e não foi calculado no A4 (descritivo, IC já robusto por run, e cada réplica reajusta o Cox em 25 a 70 mil linhas) | Nenhum: só a sensibilidade |
| 26/12/2026 | Definição de análise | Sensibilidade "censurados com t = T": o tempo que faltou (t_val ou t_mem) passa a ser a última avaliação do run. No AFT (C1, D1) e no Cox (A4), a linha censurada vira evento em T | Nenhum: só a sensibilidade |
| 26/12/2026 | Definição de análise | Sensibilidade "tempo em passos": cada tempo (t_val, t_mem e o fim do orçamento) passa a ser o passo do otimizador da mesma avaliação (`passos` do per_example.npz). O E não grava o passo por avaliação, mas o número de passos por época é fixo no run (352, run.json); os tempos do E são a época vezes 352, e r não muda | Nenhum: só a sensibilidade |
| 26/12/2026 | Definição de análise | Sensibilidades no D1: em cada uma, a previsão é refeita no C com a mesma definição (`analysis_v2.bootstrap_dstar`, 500 réplicas, semente 0) e comparada com o d* observado no D na mesma definição. A previsão congelada (`prereg/D_previsoes.json`) vale só para a primária | Nenhum: o D1 registrado continua com a previsão congelada |
| 26/12/2026 | Adição exploratória | Remoção no pré-treino em mais dois cenários (B-X, `plan_v2 extra B-X`), para testar se o B1 vale fora do modelo de 25M com ruído de tokens. B85: modelo de 85M com o LR da regra registrada (1e-3, o mesmo do C), 5M tokens, 60 épocas, ruído de tokens com ρ = 1% e 10% e d = 1 e 16. BT: modelo de 25M com os ruídos shuffled e bios, ρ = 10% e d = 1 e 16. Seeds 2 a 6, remoção na época 4 (o ramo primário do B). Cada fonte é um run novo com o desenho do A que guarda o estado da época 4; o ramo parte dele. Mesma medida e mesma regra do B1 (log10 da razão de G, ε = log10 1,5), na seção B-X do relatório (`analysis_v2.exp_BX`). Decidido depois de ver os resultados do B1, para responder ao ponto fraco de escala | Nenhum teste registrado; o `exp_B` passou a parear a fonte pelo tipo de ruído, e o relatório do B registrado ficou idêntico |
| 27/12/2026 | Definição de análise | Secundárias do B1 (pré-registro, "Secondary"): ΔPPL mínima = log10(PPL mínima de validação do ramo / da origem), pareado por semente; esquecimento das sondas = fração das sondas de ruído memorizadas na origem na avaliação da remoção que seguem memorizadas na última avaliação, no ramo e na origem (`analysis_v2.exp_B_secondary`). A definição foi escrita depois de os números serem calculados. | Nenhum: o pré-registro não previa teste para as secundárias; são reportadas como descritivas (estimativa e IC de 90%), e o relatório dos testes registrados ficou idêntico. |

## E-B: teste de remoção no controle positivo

**Motivo.** No Exp. E (CIFAR-10 com rótulos ruidosos), r medido pela perda de validação ficou entre 0,24 e
0,31, na mesma faixa dos LMs com d = 1, onde o ruído não causa a degradação. Então r sozinho não separa um
caso causal de um caso desacoplado, e o argumento causal do paper passa a depender do Exp. B. Falta mostrar
que o teste do B detecta causalidade quando ela existe. A adição foi decidida depois de ver o resultado do E
e antes de rodar qualquer ramo do E-B.

**Desenho.**
- CIFAR-10 com 20% e 40% de rótulos ruidosos, ResNet-18, seeds 2 a 6, com os mesmos hiperparâmetros do E.
- Ramos sem ruído a partir das épocas 2, 4 e 8, as mesmas do B. A época 4 é a primária, como no B.
- Até a época da remoção, o ramo repete o run do E com a mesma seed (mesma inicialização e mesma ordem; a
  GPU não reproduz bit a bit, então o tronco é parecido, não idêntico). Dali em diante, os exemplos ruidosos
  saem do treino. Cada época mantém o número de passos do run original e é completada com mais exemplos
  limpos, para a diferença vir do conteúdo dos dados e não de menos passos.
- Medida principal (depois das trocas descritas abaixo): log10 da razão entre a perda de validação mediana
  do ramo, da época da remoção ao fim, e a do run do E com a mesma seed na mesma janela. Pareada por seed, com o mesmo ε = log10 1,5 e IC 90% do B1.
- Medida secundária: a do B1, log10(G sem ruído / G com ruído), com G = perda de validação no fim menos a
  mínima. Também vão a diferença na acurácia final no teste e o veredito por época de remoção.
- Esperado: "remover muda a degradação", com IC abaixo de −ε.
- Verificação do tronco: a diferença na perda de validação na época da remoção, entre o ramo e o run do E,
  mede só o não determinismo da GPU e é reportada junto.

**Troca da medida principal (24/12/2026, logo depois da primeira versão desta nota).** A primeira versão
usava G como medida principal, igual ao B1. Ao olhar as curvas dos runs do E (o braço com ruído, já
terminado), a perda de validação com 20% de ruído volta a cair perto do fim (double descent): o mínimo
global cai entre as épocas 70 e 99 em quatro de cinco seeds, e G fica entre 0,002 e 0,6 sem acompanhar o
tamanho da piora no meio do treino. Por isso G não mede a degradação no CIFAR e passou a secundário. Na hora
da troca, só um ramo tinha dados (20%, remoção na época 2, seed 2), com efeito grande em qualquer das
medidas (acurácia final no teste de 66% para 78%), então a troca não escolhe o resultado.

**Segunda troca: da média para a mediana (24/12/2026, com 5 ramos prontos).** Com a média, dois ramos (20%,
seed 2, remoção nas épocas 4 e 8) davam perda maior sem o ruído, embora a curva do ramo ficasse abaixo da do
E em quase todas as avaliações. A causa é um pico isolado de uma só avaliação (perda de validação de 91 e de
147, as duas na época 83, com perda de treino normal). Picos assim aparecem nos runs que ajustam dados limpos,
inclusive em dois runs do E sem ruído (13 e 138), então são um artefato desse treino (LR constante, sem
decaimento) e não da remoção. A medida principal passou a ser a mediana da perda de validação na janela, que
ignora esses picos; a média continua no relatório. Esta troca foi feita depois de ver resultados dos ramos,
o que fica declarado aqui; o E-B é exploratório.

**Código.** `memgen.positive_control --clean-from k`, tarefas `plan_v2 extra E-B` e
`analysis_v2.exp_E_removal`, fora do commit registrado.

## F-B: teste de remoção no SFT real

**Motivo.** O E-B mostra que o teste de remoção detecta causa, mas no CIFAR. Falta o mesmo num LM em que o
"ruído" sabidamente faz mal. No F (SFT real, desenho do Gekhman), treinar com perguntas Unknown derruba a EM nas
Known do teste em 7, 13 e 21 pontos com 25, 50 e 75% de Unknown. A adição foi decidida em 25/12/2026, depois de
ver o F e o E-B e antes de rodar qualquer ramo do F-B.

**Desenho.**
- Qwen2.5-0.5B, LR 1e-5, 50 épocas, as mesmas frações de Unknown do F (25, 50 e 75%), seeds 2 a 6.
- Até a época k, o ramo repete o run do F com a mesma seed (mesma inicialização e mesma ordem; a GPU não
  reproduz bit a bit). Da época k em diante, as Unknown saem do treino. Cada época mantém o número de passos
  e é completada com mais Known, como no E-B.
- k = 1, 2 e 4. A primária é k = 2, entre t_val (≈ 1 época no F) e t_mem (≈ 2,75 épocas).
- Medida principal: Δ EM nas Known do teste no fim (ramo menos o run do F com a mesma seed), pareada por seed,
  IC 90%. "Recupera" se o IC fica acima de 0.
- Também vão: a fração do dano recuperada (o dano é a diferença para o F com 0% de Unknown); a medida do B1
  (log10 da razão de G, com G na perda do teste) e a do E-B (log10 da razão da perda mediana do teste, da
  remoção ao fim), as duas com ε = log10 1,5; as Unknown do treino ajustadas no fim; e a diferença no tronco.
- Esperado: recupera. Se a medida do B1 não detectar o efeito que a EM detecta, isso também é relatado, porque
  limita o que o B1 pode afirmar.

**Execução.** Sem estado intermediário (`--state-every 50`): o estado do Qwen2.5-0.5B tem ~6 GB e vários ramos
rodam juntos perto da cota de disco do nó. Na preempção, o estado continua sendo salvo.

**Código.** `memgen.real_sft train --clean-from k`, tarefas `plan_v2 extra F-B` e `analysis_v2.exp_F_removal`.
