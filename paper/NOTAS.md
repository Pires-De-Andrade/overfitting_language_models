# Notas do paper (ACL 2027 via ARR, ciclo de janeiro)

Rascunho completo em `paper/`. Este arquivo tem: como compilar, as regras do ARR, as boas práticas de
escrita usadas, a tabela que liga cada número do paper à sua fonte e o que falta.

## 0. Estado e compilação

- Arquivos: `main.tex`, `sections/*.tex`, `references.bib`, `figures/*.pdf`, `make_figures.py`,
  `acl.sty` e `acl_natbib.bst` (cópias sem alteração do repositório oficial `acl-org/acl-style-files`).
- Modo `review` (anônimo, com números de linha), artigo longo, inglês.
- Compilado com tectonic 0.17 (XeTeX), instalado em `/raid/user_gustavosilva/tools`, num passo sem GPU
  do job 40036:

  ```
  srun --jobid=40036 --overlap -n1 --gres=gpu:0 bash -c 'export TECTONIC_CACHE_DIR=/raid/user_gustavosilva/tools/tectonic-cache XDG_CACHE_HOME=/raid/user_gustavosilva/tools/tectonic-cache; cd ~/overfitting_language_models/paper && /raid/user_gustavosilva/tools/tectonic --keep-logs --keep-intermediates main.tex'

**Links do OSF (versão de envio).** O repositório é público, então os links anônimos do OSF não entram no git.
Eles ficam em `paper/osf_links.tex` (só o do D, lido de `prereg/OSF_URL_D`), e a versão de envio é
`paper/main_submission.tex`, que define `\withosf` e lê esse arquivo. Os dois estão em `.git/info/exclude`.
Compile `main_submission.tex` com o mesmo comando acima para gerar `main_submission.pdf`, que é o PDF a enviar.
O `main.pdf` do repositório sai com os links marcados como pendentes.

**Registro principal (kpycd) não vai no envio.** Verificado em 26/12 pela API do OSF: os dois links são anônimos (`anonymous: True`, contribuidor sem nome), mas o texto registrado do kpycd traz o endereço do repositório no GitHub, que tem o sobrenome do dono, e um registro não pode ser editado. Por isso o paper só linka o D (79gbw, sem nada identificável; o único anexo é o `D_previsoes.json`) e o kpycd vai como cópia anônima no material suplementar: `paper/supplementary/preregistration_main_anonymized.txt` (texto registrado literal, só com a URL e o hash do commit trocados; fora do git). O link do kpycd entra na versão final.

  ```

- Resultado (26/12, noite, depois de F2, Pythia 2.8B e 6.9B e das sensibilidades): 16 páginas, sem erros e
  sem overfull. Corpo nas páginas 1 a 8 (a Discussion termina na coluna 2 da página 8, com cerca de 4 linhas
  livres, e a seção Limitations começa logo abaixo), Ethics na página 9, referências nas páginas 9 a 12,
  apêndice nas páginas 12 a 16.
- Margem pequena: o corpo ocupa quase as 8 páginas. No Overleaf (pdfLaTeX) a quebra pode mudar algumas
  linhas; conferir que a Discussion termina na página 8. Para abrir espaço, o que sair do corpo deve ir
  para o apêndice (A.1 já tem os detalhes das sensibilidades).
- Atualização de 26/12 (noite):
  - F2 (SmolLM2-1.7B) preenchido na seção 4.2, na Tabela 2 e na Figura 2 (duas linhas novas); recupera
    menos que os Qwen2.5, e o texto diz isso (resumo, introdução, seção 4.2 e Limitations).
  - Pythia 2.8B e 6.9B na seção 4.3 e em Limitations; nota sobre os checkpoints do pythia-2.8b no Hub no
    apêndice B (parágrafo Pythia) e na Tabela 5.
  - Sensibilidades registradas: apêndice A.1 com a Tabela 3 (o que é robusto e o que é frágil), frase na
    legenda da Tabela 1, e trechos nas seções 3.1, 3.2, 3.4, 3.5, 4.1, 4.3 e em Limitations.
  - Desvios: a tabela foi dividida em duas (Tabela 4: 24 e 25/12; Tabela 5: 26/12), com as 7 linhas
    "Definição de análise" e a adição B-X.
  - Afirmações enfraquecidas: (1) "o sinal de r muda entre 1 e 4 cópias por época" saiu do resumo e da
    introdução, que agora dizem só que a ordem depende da dose; a seção 3.2 diz que os veredictos por célula
    do A3 são frágeis e que só a direção vale em todas as definições; (2) "mais dados limpos atrasam a
    memorização" (β > 0) saiu da seção 3.5 e do Related work, porque β muda de sinal nas sensibilidades;
    (3) o valor de α depende da definição de t_mem (0.599 a 1.148), então a comparação com o Pythia
    continua "sugestiva"; (4) o critério de fator 2 do D1 falha com a mediana por exemplo e com o limiar de
    30% (150M/20M), dito na seção 3.5.
  - Cortes para caber em 8 páginas: frase dos 49.5% (tokens com d = 1), r em d = 4 no A3, lista detalhada
    de d* por condição (agora só a faixa), exemplo 4.77 -> 2.84 do CX (fica na Tabela 10), ICs do Pythia
    (agora "todos os IC de 90% dentro de ±0.02"), frase de auditoria de memorização na Discussion (já está
    na Ethics), lote e bf16 no setup (estão no apêndice B).
- Figuras: `make_figures.py` lê só `results/v2/resultados_v2.md` e `results/v2/runs_v2.csv`. Rodar no nó
  de computação:
  `srun --jobid=40036 --overlap -n1 --gres=gpu:0 bash -c 'source ~/overfitting_language_models/slurm/dgx/env.sh; cd $REPO; $PY paper/make_figures.py'`.
  Também grava `figures/fig_dose_r_by_d.csv`, que confere com o "r por d" do relatório (não mudou em 26/12).
  A Figura 2 (remoção) inclui as linhas do F2-B desde 26/12.

## 1. Regras do ARR e da ACL 2027 (páginas abertas)

| Regra | Fonte |
|---|---|
| ACL 2027 recebe submissões só pelo ciclo de janeiro de 2027 do ARR. Tema especial: "Homogenization and knowledge collapse in LLMs" | https://2027.aclweb.org/calls/main/ |
| Submissão até 4/1/2027 (AoE), última data do ARR para a ACL 2027; commitment 15/3 | https://aclrollingreview.org/dates |
| Notificação 7/5, camera-ready 21/5, conferência 20 a 22/8/2027 | https://2027.aclweb.org/calls/main/ |
| Artigo longo: até 8 páginas de conteúdo; referências sem limite | https://aclrollingreview.org/cfp |
| A versão final ganha 1 página (até 9) | https://2027.aclweb.org/calls/main/ e https://acl-org.github.io/ACLPUB/formatting.html |
| Figuras e tabelas do corpo contam no limite; agradecimentos ficam fora da versão de revisão | https://acl-org.github.io/ACLPUB/formatting.html |
| Seção "Limitations" obrigatória, no fim, antes das referências, fora do limite; não pode trazer métodos ou resultados novos. Sem ela, desk reject | https://aclrollingreview.org/cfp |
| Limitations deve dizer os cuidados para interpretar os resultados, sem virar lista de trabalhos futuros; trabalhos relacionados importantes só no apêndice podem levar a desk reject | https://aclrollingreview.org/authors |
| Ethics opcional, no fim, fora do limite; Limitations e Ethics depois da conclusão, sem quebra de página | https://aclrollingreview.org/cfp e https://acl-org.github.io/ACLPUB/formatting.html |
| Apêndices depois das referências; os revisores não são obrigados a ler. Tudo que sustenta as afirmações tem de estar no corpo | https://aclrollingreview.org/cfp e https://2027.aclweb.org/calls/main/ |
| Template oficial sem alterações (A4, Times, 11 pt); modo de revisão com `\usepackage[review]{acl}` | https://aclrollingreview.org/cfp, https://acl-org.github.io/ACLPUB/formatting.html e https://raw.githubusercontent.com/acl-org/acl-style-files/master/acl_latex.tex |
| "Sustainable reviewing": cada artigo precisa de um autor qualificado para revisar; perfis completos no OpenReview, senão desk reject | https://2027.aclweb.org/calls/main/ |
| IA não pode ser autora. Uso de IA na escrita ou no código deve ser declarado no checklist, com detalhes nos agradecimentos da versão final | https://aclrollingreview.org/cfp |
| Responsible NLP Checklist no formulário de submissão (A: limitações e riscos; B: artefatos; C: computação; D: participantes humanos; E: assistentes de IA). "Sim" aponta a seção; "Não" precisa de justificativa | https://aclrollingreview.org/responsibleNLPresearch/ |
| Anonimato: sem nomes nem afiliações; autocitação na terceira pessoa; material e repositórios anonimizados (Anonymous GitHub); Dropbox e Google Drive não são aceitos | https://aclrollingreview.org/cfp |
| A versão de revisão não deve mandar o leitor para documentos, código ou dados que ele não pode acessar | https://acl-org.github.io/ACLPUB/formatting.html |
| Preprints não anônimos são permitidos a qualquer momento desde 15/2/2024; declarar na submissão | https://aclrollingreview.org/cfp e https://aclrollingreview.org/authors |
| Divulgar muito o trabalho dificulta achar revisores | https://aclrollingreview.org/anonymity/ |
| OSF: o link de visualização anonimizado esconde os nomes dos autores; exige registro privado ou sob embargo, e os arquivos do registro também precisam ser anônimos. O ARR não fala do OSF | https://help.osf.io/article/155-create-a-view-only-link-for-a-registration |
| Resposta dos autores só em texto, sem links e sem resultados novos não pedidos | https://aclrollingreview.org/authors |
| Formulário: Soundness, Excitement e Overall (1 a 5; Overall 4 = main conference, 3 = Findings), Confidence, Reproducibility. Limitações francas devem ser "rewarded, not penalized" | https://aclrollingreview.org/reviewform |
| Guia dos revisores: heurísticas que NÃO são motivo de rejeição (H1 a H17), por exemplo "não é novo" sem citar o trabalho anterior, "não é estado da arte", "resultado negativo", "simples demais". Resultados negativos sistemáticos têm valor | https://aclrollingreview.org/reviewerguidelines |

Não abri o texto completo de outras páginas (os PDFs de Peyton Jones não carregaram; não achei a página
de Neubig). Nada delas foi usado.

## 2. Boas práticas de escrita usadas

| Prática | Onde aparece no paper | Fonte |
|---|---|---|
| Separar explicação de especulação; dizer de onde vem cada ganho | Parágrafo "Interpretation (not tested here)" na Discussion; controle FBD isola a fonte da recuperação | Lipton e Steinhardt, "Troubling Trends in ML Scholarship": https://arxiv.org/abs/1807.03341 |
| Escrever o paper cedo; legendas que dizem a conclusão | Legendas das Figuras 2 e 3 terminam com a conclusão | Eisner: https://www.cs.jhu.edu/~jason/advice/write-the-paper-first.html e https://www.cs.jhu.edu/~jason/advice/how-to-write-a-thesis.html |
| Dar a resposta logo no início; precisão numérica consistente | Resumo e introdução dizem os resultados; 3 casas para estatísticas, 1 casa para pontos de EM | Ernst: https://homes.cs.washington.edu/~mernst/advice/write-technical-paper.html |
| Poucas afirmações centrais, contribuições em lista, separar o pré-registrado do pós-hoc, Figura 1 que resume o método | 4 contribuições em lista; cada análise marcada como registrada ou exploratória; Figura 1 esquemática | Nanda, "Highly Opinionated Advice on How to Write ML Papers": https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers |
| Estrutura segue o argumento; dizer como os hiperparâmetros foram escolhidos | Ordem do paper: por que o tempo não basta, depois o teste de remoção; regra do piloto de LR descrita no texto e no apêndice | Resnik: https://psresnik.github.io/writing_advice.html |
| Ajustar no teste torna o experimento "tainted" | Ponto fraco nosso: no SFT, t_val é escolhido no teste (como registrado). Está declarado em Limitations | Resnik: https://psresnik.github.io/writing_advice.html |

## 3. Checklist de envio (itens que dependem de nós)

- [x] Links do OSF: `main_submission.tex` (fora do git) põe o link anônimo do D; o registro principal vai como
      cópia anonimizada no material suplementar. Feito em 26/12.
- [x] Código: repositório no Anonymous GitHub criado em 27/12, com vencimento em ~27/05/2027 e "Remove content".
      O link fica só em `osf_links.tex` (fora do git) e aparece no rodapé `fn:osf` da versão de envio como
      "anonymized repository" clicável (a URL inteira empurrava a Discussion para a página 9). O site trata os
      termos como texto literal, não como regex: o e-mail do `.mailmap` precisa de termos próprios. Depois de
      cada atualização do repositório, conferir de novo os arquivos anonimizados.
- [ ] Perfis do OpenReview completos e um autor qualificado para revisar (sustainable reviewing).
- [x] Preencher F2, Pythia 2.8B e 6.9B (seção 4 e Limitations). Feito em 26/12.
- [x] Reportar as análises de sensibilidade registradas (seção 5 do pré-registro): apêndice A.1. Feito em 26/12.
- [x] B-X (remoção com o modelo de 85M e com ruídos shuffled e bios, DV:37): Tabela `tab:bx`. Feito em 27/12.
- [x] Análises secundárias registradas do B1 (PR:75 e PR:76): `analysis_v2.exp_B_secondary`, seção "B,
      secundárias registradas" de R; parágrafo no apêndice A.1 e frase na seção 3.3. Feito em 27/12.
- [x] Licenças (conferidas em 27/12 na API do Hugging Face e no GitHub): TinyStories CDLA-Sharing-1.0,
      FineWeb-Edu ODC-By, EntityQuestions MIT, PopQA MIT (repositório do código), CIFAR-10 sem licença,
      Qwen2.5-0.5B e -Instruct Apache-2.0, Qwen2.5-3B Qwen Research License, SmolLM2 Apache-2.0, Pythia
      Apache-2.0, amostras do Pile da EleutherAI sem licença declarada. Templates: `karev2025biographies`.
- [x] Uso de assistentes de IA: texto da Ethics confirmado pelos autores em 27/12 (lista de usos completa;
      código, números e texto conferidos). No envio, responder "Yes" no item E1 apontando para a Ethics, e
      repetir o texto nos Acknowledgments da versão final.
- [x] Total de GPU-horas (apêndice C): 720 tarefas de GPU, 405 h de tarefa, 237 GPU-horas de ocupação em 4
      H100 de 80 GB, de 23/12 17:44 a 27/12 03:49. Fonte: `shared/queue/done/*.json` (minutes, end, gpu). Feito em 27/12.
- [x] Metadados das 53 referências conferidos em 27/12 (seção 6). Corrigido: SmolLM2 saiu no COLM 2025;
      páginas acrescentadas em PopQA, EntityQuestions, ResNet e GPT-NeoX.
- [ ] Responsible NLP Checklist: A1 = Limitations; A2 = Ethics (riscos); B = artefatos (Ethics e seções 2 e
      4; B3/B4: pessoas fictícias, sem dados pessoais); C1 a C4 = apêndices B e C, ICs de 90% e 5 sementes;
      D = não se aplica; E1 = Ethics, "Use of AI assistants".

## 4. Rastreabilidade: cada número do paper e sua fonte

Abreviações: **R** = `results/v2/resultados_v2.md` (número da linha, versão gerada em 26/12 às 21:13);
**S** = `results/v2/sensibilidade_v2.md` (linha, versão de 26/12 às 12:20); **CSV** = `results/v2/runs_v2.csv`;
**DV** = `docs/desvios_v2.md` (linha); **PR** = `docs/preregistration_v2_en.md` (linha);
**PL** = `docs/plano_v3.md` (linha); **SRC** = código em `src/memgen/`. Conversões: redução percentual
de G ou da perda = 1 - 10^x; fator = 10^|x| ou 2^|log2|; pontos = 100 x (fração).

Atenção: o relatório R foi regenerado em 26/12 à noite (entraram F2 e Pythia 2.8B e 6.9B), e as linhas a
partir da R:171 mudaram. As referências abaixo já usam a versão nova.

### Resumo e introdução

| Afirmação no paper | Fonte | Conta |
|---|---|---|
| Ruído até 30% dos tokens não move o ótimo de validação | R:10, R:15, R:19 (A1, os 3 tipos "equivalente") | |
| Se o ruído é memorizado antes ou depois do ótimo depende da dose (sem dizer onde o sinal troca) | R:72 a R:83 ("r por d" do C); R:23 a R:31 (A3); direção robusta: S:27, S:29, S:31 (A4 por dose, "não") e S:37 (α, "não") | |
| Remover o ruído mantém a degradação dentro da margem nas 12 condições | R:51 a R:62 (todas "remover não muda a degradação") | |
| As duas conclusões (A1 e B1) valem em todas as sensibilidades registradas | S:10 a S:12 e S:33 a S:36 (coluna "muda?" = não) | |
| Muda o gap em menos de 7% nas 12 condições | R:58 (limite inferior -0.032) | 1 - 10^-0.032 = 7.1% |
| Controle positivo: perda de validação 31% a 44% menor; 19 a 32 pontos de acurácia | R:109 (-0.162; +0.189), R:112 (-0.251; +0.321) | 1 - 10^-0.162 = 31.1%; 1 - 10^-0.251 = 43.9% |
| SFT: remover recupera 92% a 102% da perda nas Known | R:184, R:187, R:190 ("fração do dano recuperada" 1.02, 0.94, 0.92; k = 2) | |
| 78% a 84% numa segunda família de modelos | R:233, R:234 (fração do dano recuperada 0.78 e 0.84) | |
| A recuperação vem da remoção (controle) | R:273 a R:276 (FBD e fill - drop) | |
| Estatísticas de perda chamam a mudança de desprezível, nas 9 condições | R:183 a R:191 ("medida do B1 ... (equivalente)", "medida do E-B ... (equivalente)") | |
| Modelo 6x maior | DV:21 (Qwen2.5-3B contra 0.5B) | 3 / 0.5 = 6 |
| Tempo de memorização escala como d^-0.96 | R:69 (alpha = 0.963) | |
| Previsão de d* fora do intervalo de 90% nas duas condições, dentro do fator 2 | R:90, R:91 | |
| Expoente do Pythia (160M a 6.9B) próximo do controlado | R:165 a R:176 | |

### Seção 2 (setup)

| Afirmação | Fonte | Conta |
|---|---|---|
| t_val pelo UP2 de Prechelt; t_mem = primeira avaliação com > 50% das sondas; sonda = últimos 16 tokens dados os 16 primeiros | PR:22 a PR:29 | |
| G = perda final de validação menos a mínima | PR:32 | |
| TOST no IC de 90%, epsilon = log10 1.5 | PR:33, PR:34 | log10 1.5 = 0.176 |
| Avaliação a cada 1/4 de época até a época 10, depois a cada época | PR:35, PR:36 | |
| Ramo da remoção: mesmo estado salvo (pesos e otimizador), mesmo fluxo limpo | PR:67 a PR:70 | |
| CIFAR e SFT: cada época do ramo completada com exemplos limpos | DV:11, DV:17 e seções E-B e F-B do DV (a partir da DV:38) | |
| Tamanhos 6.0M, 25.2M, 85.1M, 154.3M, 302.3M sem embeddings | SRC `model.py` SIZES (linhas 18 a 24) | contagem exata de atenção, MLP, vieses e LayerNorms por camada, vezes o número de camadas |
| Vocabulário de 4.096, contexto 512, AdamW sem regularização, 300 passos de aquecimento e LR constante (lote 128 x 512 e bf16 no apêndice B) | `configs/world.yaml`:44; PR:41, PR:42 | |
| 2.000 pessoas conhecidas, 6 atributos, 8 biografias novas por pessoa a cada época | `configs/world.yaml`:25; README.md:132; PR:20 | |
| Sementes 2 a 6; 0 e 1 só para pilotos | PR:42, PR:43 | |
| Registro em 23/12/2026; previsões do D em 25/12/2026 | PR:3; PR:98; `prereg/osf_registro_D_en.txt` | |
| Holm dentro de A1 (3 testes) e B1 (4); oito análises de sensibilidade | PR:157; PR:142 a PR:146 | |

### Seção 3 (pré-treino controlado)

| Afirmação | Fonte | Conta |
|---|---|---|
| A: 25M, 5M tokens, 60 épocas, LR 8e-4; 140 runs | PR:50; CSV (etapa A = 140 linhas) | |
| A1: -0.009 [-0.019, 0.002]; 0.002 [-0.011, 0.016]; -0.048 [-0.061, -0.034]; p Holm < 0.001 | R:10, R:15, R:19 (p Holm 0.0000) | |
| t_val cerca de 10% mais cedo (bios) | R:19 | 10^-0.048 = 0.895 |
| Os três vereditos do A1 valem em todas as sensibilidades | S:10 a S:12; S:81 a S:113 | |
| t_val = 8.75 nos 5 runs limpos; entre 7.75 e 11 nos 135 runs com ruído | CSV: etapa A, rho = 0 contra rho > 0, coluna t_val | |
| PPL mínima cerca de 6% maior (tokens, shuffled); igual (bios) | R:14 (0.027), R:18 (0.024), R:22 (-0.001) | 10^0.027 = 1.064; 10^0.024 = 1.057 |
| A4: HR por dobra de d 2.52, 2.31, 1.75 | R:43, R:41, R:39 (2.524, 2.305, 1.749; IC 95% robusto) | |
| A3: bios d = 1, r = 0.220 e 0.441; d = 16 de -0.278 a -0.475, todos diferentes | R:23 a R:31 | |
| A3 frágil: 9 das 10 células com veredito mudam em alguma sensibilidade | S:13 a S:26 ("sim" nas linhas 13, 14, 16, 18, 20, 22, 23, 25, 26; "não" na 15) | O pedido de 26/12 dizia 8 de 10; a contagem no arquivo é 9 |
| Mudanças vêm sobretudo da mediana por exemplo, dos limiares e das margens | S:13 a S:26 (mediana por exemplo em 6 células, ε em 6, limiares em 3, primeiro acerto em 2) | |
| Mediana por exemplo = primeira avaliação com mais da metade das sondas memorizadas de vez | DV:30; SRC `analysis_sens.py`:8 a 10 | |
| Com a mediana por exemplo, r em d = 16 fica perto de zero ou positivo para tokens e shuffled | S:208 (0.561), S:239 (0.487), S:270 (0.016), S:318 (0.166) | |
| "Muitas sondas são esquecidas e reaprendidas" | Inferência: a mediana por exemplo (memorização estável) põe t_mem muito depois do limiar de 50% (S:284 contra S:287: -0.097 para 0.778) | 10^(0.778 + 0.097) = 7.5 vezes mais tarde |
| r > 0 em d = 1 onde dá para estimar, em todas as definições | S:123 a S:133, S:157 a S:167, S:192 a S:198, S:226 a S:229, S:254 a S:260, S:308 | |
| Direção robusta: A4 por dose e sinal de α | S:27, S:29, S:31, S:37 | |
| C: 60 runs, 4 tamanhos x 3 tamanhos de dados, rho = 1%, 4 doses, 30 épocas | PR:83, PR:84; CSV (etapa C = 60) | |
| Figura 3 (C): r médio por dose | R:72 a R:83 ("r por d"); `figures/fig_dose_r_by_d.csv` | |
| B: 60 ramos, remoção nas épocas 2, 4 e 8, até a época 60 | PR:67, PR:68; CSV (etapa B = 60) | |
| B1 primários: -0.009, -0.001, -0.027, -0.011 e ICs | R:52, R:55, R:58, R:61 | |
| p Holm 0.0014 e 0.0022 | R:58, R:61 | |
| G cerca de 6% menor (d = 1) e 2.5% (d = 16) | R:58, R:61 | 1 - 10^-0.027 = 6.0%; 1 - 10^-0.011 = 2.5% |
| Menor limite de IC entre os 12: -0.032, G cerca de 7% menor | R:58 | 1 - 10^-0.032 = 7.1% |
| B1-K: -1.1 a +0.1 pontos na época 4 | R:199, R:202, R:205, R:208 (-0.008, -0.002, 0.001, -0.011) | |
| CIFAR-10: ResNet-18, sem aumento de dados, SGD, LR constante, 100 épocas, 5 sementes, ruído de 20% e 40% | PR:105 a PR:108; SRC `positive_control.py`:12 a 15 e :72 | |
| E1: -1.041 [-1.210, -0.872] diferente; 0.079 [-0.544, 0.702] inconclusivo; previsto equivalente | R:98, R:100 | |
| Melhor acurácia cerca de 10 vezes depois de t_mem (20%) | R:98 | 10^1.041 = 11.0 |
| E1 nunca fica equivalente nas sensibilidades | S:540 a S:569 (nenhuma linha "equivalente") | |
| Sensibilidade UP2: 0.237 e 0.307 | R:99, R:101 | |
| E-B na época 4: -0.162 [-0.174, -0.151] e -0.251 [-0.261, -0.241]; +18.9 e +32.1 pontos | R:109, R:112 | |
| 40% "diferente", 20% "equivalente" (dentro da margem) | R:109, R:112 | |
| Com ε = log10 1.25, o braço de 20% vira diferente e os 4 B1 primários seguem equivalentes | S:580; S:416, S:426, S:436, S:446 | log10 1.25 = 0.097 |
| Efeitos do pré-treino 6 a 9 vezes menores que os do controle | R:58 (-0.027) contra R:109 e R:112 | 0.162 / 0.027 = 6.0; 0.251 / 0.027 = 9.3. Atenção: compara a estatística G (B1) com a mediana da perda (E-B) |
| C1: alpha 0.963 [0.880, 1.047], beta 0.119 [0.048, 0.191], gamma 0.526 [0.464, 0.588] (IC 95%) | R:69 a R:71 | |
| Sinais de α e γ robustos; α de 0.599 a 1.148 nas definições das sensibilidades | S:37, S:39; S:459 a S:465 (mínimo 0.599 em S:462, máximo 1.148 em S:460) | |
| Sinal de β não é robusto (inclui 0 no limiar de 30%; < 0 com primeiro acerto) | S:38; S:475, S:478, S:483 | |
| d* observado de 1.8 (300M) a 14.0 (6M com 20M); 6M com 80M sem d* | R:72 a R:83 (1.808 em R:79; 13.954 em R:76; R:80 vazio) | arredondado a 1 casa |
| D: previsto 5.38 e 3.47; observado 6.459 e 2.216; intervalos [5.245, 5.525] e [3.414, 3.524] | R:90, R:91 | |
| Erros de fator 1.2 e 1.6 | R:90, R:91 (abs(log2) 0.26 e 0.65) | 2^0.26 = 1.20; 2^0.65 = 1.57 |
| O D1 falha em todas as definições; o fator 2 falha com a mediana por exemplo (as duas) e com o limiar de 30% (150M/20M) | S:509 a S:530 (S:512: 9.38; S:524: 1.16; S:526: 1.21) | |
| Intervalo com menos de 3% para cada lado | R:90, R:91 | 5.245/5.38 = -2.5%, 5.525/5.38 = +2.7%; 3.414/3.47 = -1.6%, 3.524/3.47 = +1.6% |
| Intervalo por bootstrap de runs dentro de cada condição do C | PR:96 | |
| CX: LR 2 a 4 vezes maior; d* muda até 1.7x | R:151 a R:155 (85M com 5M: 4.77 para 2.84) | 4.77 / 2.84 = 1.68 |

### Seção 4 (além do cenário controlado)

| Afirmação | Fonte | Conta |
|---|---|---|
| W: 35 runs | DV:18; PL:82 | 5 limpos + 20 com ruído + 10 ramos |
| W: t_val -0.016 [-0.040, 0.008]; PPL 0.021 [-0.000, 0.042]; r -0.347 e -0.425; B1 0.001 [-0.003, 0.005] e 0.000 [-0.002, 0.003] | R:216, R:219, R:220, R:221, R:222, R:223 | |
| SFT: 12 relações do EntityQuestions, filtros do Gekhman, SliCK com 10 conjuntos de 4 exemplos e 16 amostras | SRC `real_sft.py`:12 a 26 e :1233 a :1237; PR:127 | |
| 2.000 perguntas; 0, 25, 50, 75% Unknown; 50 épocas; sementes 2 a 6; t_val = maior EM no teste | PR:127 a PR:131 | |
| LR 1e-5 pela regra do piloto | DV:10 | |
| F: r 0.431, 0.489, 0.497; quedas 0.074, 0.133, 0.207 | R:162 a R:164 | t_mem/t_val = 10^0.431 = 2.70 a 10^0.497 = 3.14 |
| F-B (k = 2): +5.1 [3.0, 7.2], +10.5 [9.7, 11.3], +19.5 [18.3, 20.7]; recupera 102%, 94%, 92% | R:184, R:187, R:190 | |
| k = 1: 89% a 100%; k = 4: 82% a 85% | R:183, R:186, R:189; R:185, R:188, R:191 | |
| FBD: 9.7 [8.7, 10.8] e 19.3 [18.3, 20.3]; 86% e 91% | R:273, R:274 | |
| Fill - drop: +0.8 [-0.4, 2.1] e +0.2 [-0.3, 0.7] | R:275, R:276 | |
| Estatística B1 no F-B entre +0.033 e +0.106, todas equivalentes | R:183 a R:191 | |
| EM das Known recupera até 20.0 pontos | R:189 (0.200) | |
| FI: r 0.473, 0.607, 0.481; quedas 6.5, 13.7, 20.5; FI-B 11.1 e 21.1, 92% e 94% | R:241 a R:245 | |
| FL (3 sementes): r 0.519 e 0.460 (inconclusivo); quedas 16.2 e 21.6; FL-B 11.8 e 17.9, 118% e 104% | R:252 a R:255 | |
| FQ: r 0.670, 0.462, 0.506; quedas 10.9, 13.7, 15.5; FQ-B 10.9 e 13.6, 111% e 86% | R:262 a R:266 | |
| Nas três variações Qwen2.5 (FI, FL, FQ): r de 0.460 a 0.670; recuperação de 86% a 118% | R:241 a R:266 | r mínimo 0.460 (R:253), máximo 0.670 (R:262); recuperação 0.86 (R:266) a 1.18 (R:254) |
| F2 (SmolLM2-1.7B): r 0.284 (inconclusivo), 0.364, 0.457; quedas 6.7, 12.5, 16.1 | R:230 a R:232 | |
| F2-B (k = 2): +7.9 [7.1, 8.8] e +13.8 [12.9, 14.7]; recupera 78% e 84% | R:233, R:234 | |
| F2: LR 1e-5 escolhido pelo piloto com a regra do F | DV:19, DV:28 | |
| F2 recupera menos que qualquer configuração Qwen2.5 (86% a 118%) | R:184 a R:190, R:244, R:245, R:254, R:255, R:265, R:266, R:273, R:274 (mínimo 0.86 em R:266 e R:273) | |
| Estatísticas de perda equivalentes em FI, FL, FQ e F2 | R:244, R:245, R:254, R:255, R:265, R:266, R:233, R:234 | |
| A regra de LR vale nos runs de 50% de FI e FL | DV:29 | |
| Pythia: 53.687 sequências, 8 faixas de duplicatas, sufixo de 32 tokens, 24 checkpoints | PR:121 a PR:123 | |
| Pythia alpha: 1.209, 1.005, 0.964, 0.970, 0.916, 0.877 (160M, 410M, 1B, 1.4B, 2.8B, 6.9B) | R:167, R:173, R:169, R:165, R:171, R:175 | |
| Todos os IC de 90% dentro de ±0.02 | R:165, R:167, R:169, R:171, R:173, R:175; nível 0.90 em SRC `analysis_v2.py` (fit_alpha, level=0.90) | maior meia-largura: 2.8B, (0.935 - 0.897)/2 = 0.019 |
| Com covariáveis de previsibilidade: 0.755 a 0.937 | R:166, R:168, R:170, R:172, R:174, R:176 | |
| pythia-2.8b: 17 dos 24 checkpoints do Hub com os pesos do modelo final no arquivo principal; corrigido | DV:27 | |

### Discussion, Limitations, Ethics

| Afirmação | Fonte | Conta |
|---|---|---|
| Perda de cerca de 20 pontos nas Known | R:164 (queda 0.207) | |
| 3B com só 3 sementes | R:252 (n = 3); DV:21 | |
| Segunda família recupera menos (78% a 84%) | R:233, R:234 | |
| Pythia de 160M a 6.9B | R:165 a R:176 | |
| B-X (85M, shuffled e bios) na fila | DV:37 | |
| Margem log10 1.25: braço de 20% diferente, B1 primários equivalentes | S:580; S:416, S:426, S:436, S:446 | |
| Sensibilidade: nada muda em A1, B1, D1, sinais de α e γ, A4 por dose; A3 muda em 9 de 10; β, fator 2 do D1, E1 e E-B frágeis | S:10 a S:45; S:509 a S:530 | |
| E-B: medida trocada duas vezes | DV:61 a DV:76 | |
| Melhor LR 2 a 4 vezes maior, PPL mínima 1.2% a 3.0% menor | R:116 a R:145 (Exp. P) | 6M 2x -1.2%; 25M 4x -2.1%; 85M 4x -3.0%; 150M 2x -1.6%; 300M 2x -2.1% |
| LR de A e B: PPL do piloto 4% acima do melhor (5.972 contra 5.729) | R:126, R:129 | 5.972 / 5.729 = 1.042 |
| Regra do piloto escolheu o maior LR da grade em todos os tamanhos | DV:12 | |

### Apêndice

| Afirmação | Fonte | Conta |
|---|---|---|
| A.1: oito sensibilidades | PR:142 a PR:146 | |
| A.1: B1 só admite margens e bootstrap; quais sensibilidades entram em cada teste | S:59 a S:68 | |
| A.1: A1 em passos +0.107 a +0.158, dentro de ε | S:83, S:96, S:109 | ICs [0.136, 0.157], [0.145, 0.171], [0.094, 0.121], todos < 0.176 |
| A.1: tokens com ρ = 10% e d = 4: r = 0.778 com a mediana por exemplo, contra -0.097 | S:287, S:284 | |
| A.1: d = 16 com a mediana por exemplo, r de -0.184 a +0.561 | S:143, S:177, S:208, S:239, S:270, S:318 | |
| A.1: 4 células sem veredito primário ganham veredito "diferente" com r > 0 (0.597 a 0.878) | S:191 a S:198, S:222 a S:229, S:253 a S:260, S:301 a S:308 | mínimo 0.597 (S:257), máximo 0.878 (S:308) |
| A.1: α por exemplo (Weibull) 0.378 e 0.634 | S:466, S:467 | |
| A.1: bootstrap do A4 não calculado | S:71 | |
| Tabela 3 (sensibilidades) | S:10 a S:45 | A4 por 10x ρ: primária "inclui 1" em bios e shuffled e "< 1" em tokens (S:28, S:30, S:32) |
| Tabelas 4 e 5 (desvios, 29 linhas) | DV:9 a DV:37, uma linha cada, traduzida e resumida | |
| Nota do Pythia 2.8B (apêndice B) | DV:27 | |
| E-B com a média: -0.122 [-0.244, 0.001] e -0.291 [-0.297, -0.284]; com G: -3.345 [-5.401, -1.290] e -4.042 [-5.854, -2.230] | R:109, R:112 | |
| Tabela de B1 completa (12 linhas, com delta log10 t_val) | R:51 a R:62 | |
| Tabela de E-B (6 linhas) | R:108 a R:113 | pontos = 100 x delta acurácia |
| Tabela de F-B (9 linhas) | R:183 a R:191 | |
| Tabela de CX | R:151 a R:155; R:116 a R:145 | |
| Hiperparâmetros do LM | SRC `model.py`:15 a 24; PR:41, PR:42, PR:79 a PR:81 | |
| Hiperparâmetros do CIFAR | SRC `positive_control.py`:12 a 15, :72, :165 a :170 | |
| Hiperparâmetros do SFT | SRC `real_sft.py` (docstring e argumentos, linhas 37 a 40 e 1223 a 1241) | |
| Nenhum run de pré-treino divergiu | CSV (coluna diverged, soma 0) | |
| Computação: H100, cerca de 45 h de relógio até o fim do C, tempos por run | PL:157 a PL:171 (medido em 25/12). Não vem de `results/v2` | |

## 5. Pontos fracos que um revisor vai atacar

1. Escala: pré-treino controlado com no máximo 300M parâmetros, muitas épocas e até 80M tokens; o teste de
   remoção no pré-treino só com o modelo de 25M e só com ruído de tokens aleatórios (o B-X, com 85M e outros
   ruídos, está na fila).
2. As evidências causais mais fortes (E-B, F-B, FBD, FI, FL, FQ) são exploratórias; a medida primária do E-B
   mudou depois de ver resultados.
3. O controle positivo registrado (E1) não saiu como previsto, e a margem epsilon é grosseira: o braço de 20%
   do controle seria "equivalente" com um efeito de 31%. Atenuado: com ε = log10 1.25 (sensibilidade
   registrada) esse braço vira "diferente" e os 4 B1 primários seguem "equivalentes".
4. O critério primário do D falhou; o LR registrado ficou na borda da grade, e A e B usam um LR cuja PPL é 4%
   pior que a do melhor LR.
5. Sensibilidades: A1, B1, D1, os sinais de α e γ e o A4 por dose são robustos, mas os veredictos por célula
   do A3 mudam em 9 de 10 células, β muda de sinal, o critério de fator 2 do D1 falha em duas definições e o
   valor de α vai de 0.599 a 1.148. A história do "tempo não basta" fica apoiada na direção (mais cópias,
   memorização mais cedo) e no E1, não no ponto exato em que r troca de sinal. No SFT, t_val é escolhido no
   teste. A segunda família (SmolLM2-1.7B) recupera menos (78% a 84%). Novidade: sobreposição com Gekhman et
   al. (2024), Kaplan et al. (2026), KnownPatch (Dang et al., 2026) e Carlini et al. (2019).
6. Análises secundárias registradas do B1: reportadas em 27/12 (apêndice A.1).

## 6. Referências a conferir

Entradas marcadas "nota" em `references.bib` vêm da seção 6 de `docs/nota_literatura.md`. As entradas
"added" são referências padrão de dados, modelos e métodos, escritas de memória; conferir autores, ano e
local antes de enviar: `eldan2023tinystories`, `penedo2024fineweb`, `sciavolino2021entityquestions`,
`mallen2023popqa`, `qwen2025qwen25`, `allal2025smollm2`, `biderman2023pythia`, `black2022gptneox`,
`he2016resnet`, `krizhevsky2009cifar`, `schuirmann1987tost`, `lakens2017equivalence`,
`loshchilov2019adamw`. As licenças da Ethics foram conferidas em 27/12 (seção 3).

**Conferência de 27/12.** Todas as 53 entradas foram conferidas: título, autores e ano pelo arXiv (35 com
identificador arXiv) ou pelo Crossref (DOIs da ACL Anthology, NeurIPS, CVPR, TACL e periódicos), e o local
das entradas de 2024 a 2026 pelo OpenReview. `krizhevsky2009cifar` (relatório técnico) e
`karev2025biographies` (API do Hugging Face) foram conferidas à parte. Diferenças achadas: SmolLM2 estava
como arXiv e saiu no COLM 2025; faltavam páginas em 4 entradas. Nada mais mudou.


## B-X (27/12)

Números da Tabela `tab:bx` e da frase do B1 em `pretraining.tex`: seção "Exp. B-X" de `results/v2/resultados_v2.md` (8 linhas, todas "remover não muda a degradação"). O `\todo` do B-X em Limitations foi resolvido. Para caber nas 8 páginas, a tabela do apêndice não traz o Δlog10 t_val (está no relatório). O fim da Discussion é marcado por `\label{end:discussion}`: confira no `main.aux` que a página é 8.


## Secundárias do B1, licenças e GPU-horas (27/12)

ΔPPL mínima (apêndice A.1): R:69 a R:80, coluna "estimativa" (Δlog10 pareado ramo menos origem, de -0.017 a
+0.003; 10^0.017 = 1.04). Esquecimento das sondas: coluna "extra" das mesmas linhas (fração das sondas
memorizadas na época da remoção que seguem memorizadas na última avaliação, ramo e origem). Para caber nas 8
páginas, a frase nova da seção 3.3 entrou na última frase do parágrafo do B, e a Discussion perdeu a pergunta
retórica do início de "Interpretation".
