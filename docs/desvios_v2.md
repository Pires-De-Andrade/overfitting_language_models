# Desvios e adições depois do registro (v2)

O pré-registro (docs/preregistro_v2.md) foi registrado no OSF em 23/12/2026, no commit 6bdc5e7. Toda
mudança posterior no desenho, na análise ou na execução entra aqui, com data, antes de ver o resultado
que ela afeta.

| Data | Tipo | O que mudou | Efeito nos testes registrados |
|---|---|---|---|
| 24/12/2026 | Execução | A reserva de memória das tarefas P_LR_85M_lr0.001 (seeds 0 e 1) subiu de 24 para 32 GB. Elas tinham falhado por falta de memória com três tarefas na mesma GPU e rodaram de novo do início | Nenhum: mesmos argumentos e mesmo código |
| 24/12/2026 | Aplicação de regra registrada | LR do SFT real (Exp. F): 1e-5. É o menor LR do piloto com mais de 50% das Unknown ajustadas em 50 épocas (no piloto, 100%) | Nenhum: é a regra registrada |
| 24/12/2026 | Adição exploratória | Teste de remoção no controle positivo (E-B), descrito abaixo | Nenhum: não muda nenhum teste registrado e é reportado à parte, como adicional |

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
- Medida principal: log10 da razão entre a perda média de validação do ramo, da época da remoção ao fim, e a
  do run do E com a mesma seed na mesma janela. Pareada por seed, com o mesmo ε = log10 1,5 e IC 90% do B1.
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

**Código.** `memgen.positive_control --clean-from k`, tarefas `plan_v2 extra E-B` e
`analysis_v2.exp_E_removal`, fora do commit registrado.
