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
| 25/12/2026 | Análise exploratória pós-hoc | Com o F-B parcial (11 de 45 ramos), remover as Unknown recupera de 76 a 100% da perda nas Known, mas a medida do B1 (G na perda do teste) não acompanha esse efeito. Por isso entrou no relatório o B1 numa medida de conhecimento: Δ cloze das biografias de K retidas no fim (`analysis_v2.exp_B_knowledge`). Decidida depois de ver esses resultados, e declarada como pós-hoc | Nenhum: o B1 registrado não muda |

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
