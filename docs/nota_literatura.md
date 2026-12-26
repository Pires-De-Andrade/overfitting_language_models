# Nota de literatura: novidade do paper v2 (ACL 2027)

*Versão de 25/12/2026. Busca feita em arXiv, ACL Anthology, OpenReview e nas páginas de ICLR, NeurIPS, ICML, COLM e
PMLR, com atenção a 2024, 2025 e 2026. Cada referência da seção 6 foi conferida na página do arXiv, da ACL
Anthology, dos anais ou no Crossref.*

**Resumo.** Não achamos nenhum trabalho que teste, com intervenção no meio do treino, se memorizar dados sem padrão
causa a piora da validação num LM. As peças isoladas existem. Já se observou o momento da memorização em relação ao
ótimo de validação (Carlini et al. 2019; Tirumala et al. 2022; Slack e Al Moubayed 2025). Também já se mostrou que
mais repetições aceleram a memorização (Carlini et al. 2023; Hubble), e o dano das Unknown no SFT vem do Gekhman. O
que é novo é a combinação: o sinal de r que muda com a dose, o teste de remoção com controle positivo, a lei de dose
com previsão pré-registrada e, no SFT, a separação entre perda e conhecimento.

## 1. Veredito de novidade por afirmação

| # | Afirmação | Veredito | Mais próximo | Diferença |
|---|---|---|---|---|
| 1 | Momento da memorização de dados sem padrão contra o ótimo de validação, com inversão perto de 2 cópias por época | Parcialmente feito | Carlini et al. 2019 (Secret Sharer, seção 7.2); Tirumala et al. 2022; Slack e Al Moubayed 2025 (TACL) | Eles observam um único ponto. A exposição do canário para de subir no mínimo da perda de teste (LSTM, um canário), texto natural é memorizado antes do overfitting, e no fine-tuning a memorização vem antes do ótimo. Ninguém mede a dependência da dose, a inversão do sinal nem testa equivalência |
| 2 | Ramos contrafactuais que tiram o ruído no meio do treino a partir do mesmo estado; desacoplamento nos LMs; controle positivo no CIFAR | Novo | Hernandez et al. 2022 (supõe, sem intervir, que memorizar dados repetidos causa o pico de dano); Huang, Yang e Potts 2024 (controle e tratamento a partir do mesmo checkpoint, mas injetando, não removendo) | Não achamos remoção no meio do treino usada como teste causal da piora da validação em LMs. Ramificar de um checkpoint não é técnica nova. Novo é usá-la como teste, com controle positivo e TOST |
| 3 | Lei de dose t_mem ∝ d^-α (α ≈ 0,96) com tamanho de modelo e de dados, e previsão pré-registrada de d* | Parcialmente feito | Carlini et al. 2023; Tirumala et al. 2022; Wei et al. 2026 (Hubble); Nguyen, Norman e Reddy 2026 | Já se sabe que mais repetições, modelos maiores e corpus menor aceleram a memorização. Não achamos lei para o tempo até memorizar em função de (d, N, P), nem o d* em que ela cruza o ótimo de validação, nem previsão fora da amostra registrada antes |
| 4 | SFT no desenho do Gekhman: Unknown memorizadas depois do ótimo; dano de 7 a 21 pontos nas Known; remoção a partir da época k recupera 76% a 102%; a perda de validação não vê a recuperação | Parcialmente feito | Gekhman et al. 2024 (EMNLP); Kaplan et al. 2026 (COLM); Dang et al. 2026 (Findings ACL, KnownPatch); Mousavi et al. 2026 | O momento e o dano já estão no Gekhman e no Kaplan. Remover as Unknown no meio do treino é novo: o Gekhman filtra antes do treino e o KnownPatch acrescenta Known no fim sem tirar as Unknown. Que a perda não acompanha o conhecimento já foi dito no pré-treino contínuo (Mousavi et al. 2026; Liao et al. 2025), mas não no SFT nem com remoção |
| 5 | Pythia: tempo de memorização em função das duplicatas na Pile | Parcialmente feito | Biderman et al. 2023; Prashanth et al. 2025; Lesci et al. 2024; Eichin et al. 2026 | O Pythia já foi muito estudado por duplicatas e por checkpoint. O expoente do tempo até memorizar (modelo de sobrevivência) comparado com a lei controlada acrescenta pouco. Serve como validade externa, não como contribuição |
| 6 | Estudo pré-registrado (OSF) com regras de decisão fixas | Novo no tema, não como prática | van Miltenburg et al. 2021 (NAACL); Søgaard et al. 2023 (EACL); Reuver et al. 2024 (LREC-COLING); workshop de pré-registro do NeurIPS 2020 | Pré-registro existe em NLP, mas é raro. Não achamos estudo pré-registrado sobre memorização em LMs. É força de método, não contribuição científica |

## 2. Os trabalhos mais próximos

1. **Carlini et al. 2019, The Secret Sharer (USENIX Security).** Canários de dígitos aleatórios num LSTM de
   caracteres. Na seção 7.2, a exposição do canário sobe até a época 10, onde a perda de teste é mínima, e para de
   subir depois; os autores concluem que a memorização "não é devida ao sobretreino". *Nosso:* trata o momento como
   tempo de evento, varia a dose e mostra que o sinal de r depende dela (depois do ótimo com 1 cópia por época, antes
   com 4 e 16). É a referência que um revisor mais provavelmente vai citar contra a afirmação 1.
2. **Tirumala et al. 2022, Memorization Without Overfitting (NeurIPS).** Define overfitting como a primeira época em
   que a perplexidade de validação sobe e mostra que modelos maiores memorizam mais, e mais rápido, antes desse
   ponto. Usa texto natural, sem canários. *Nosso:* dados sem padrão com dose controlada. A v1 rejeita, na dose de 1
   cópia por época, a leitura de que o ruído é memorizado antes do ótimo.
3. **Slack e Al Moubayed 2025 (TACL 13).** No fine-tuning de Pythia, Llama 3 e Mistral (1,4B a 70B), a memorização
   verbatim sobe nas primeiras épocas e muitas vezes chega ao pico antes do ótimo da perplexidade de validação. Os
   autores propõem um escore de n-gramas como critério de parada. *Nosso:* pré-treino, ruído sem padrão, dose, e o
   teste causal de que essa memorização não move a validação.
4. **Tänzer, Ruder e Rei 2022 (ACL).** No fine-tuning com rótulos ruidosos, o BERT passa por três fases: ajuste,
   platô e memorização. Na última, memoriza o ruído e a validação piora. *Nosso:* LMs gerativos no pré-treino, com
   dose e intervenção. Serve para mostrar que a pergunta é da comunidade de ACL.
5. **Hernandez et al. 2022, Scaling Laws and Interpretability of Learning from Repeated Data (arXiv).** Repetir muitas
   vezes uma fração pequena dos dados gera double descent e um pico de dano. Os autores supõem que o pico vem de
   memorizar os dados repetidos. *Nosso:* testa essa suposição com intervenção, para dados sem padrão, e não acha
   efeito. É o melhor gancho para a afirmação 2.
6. **Huang, Yang e Potts 2024, Demystifying Verbatim Memorization (EMNLP).** Continua o pré-treino de checkpoints do
   Pythia com e sem sequências injetadas, com controle e tratamento a partir do mesmo checkpoint. Mostra que memorizar
   exige um número não trivial de repetições. *Nosso:* remove em vez de injetar, mede o efeito na validação e não só
   na memorização, e ajusta uma lei de dose.
7. **Chang et al. 2024, How Do LLMs Acquire Factual Knowledge During Pretraining? (NeurIPS).** Injeta fatos novos no
   meio do pré-treino do OLMo. O esquecimento segue lei de potência nos passos e é mais rápido com dados duplicados.
   *Nosso:* tempo até memorizar em função da dose, e a relação com o ótimo de validação.
8. **Wei et al. 2026, Hubble (ICLR 2026).** Modelos de 1B e 8B com inserções controladas (livros, biografias,
   conjuntos de teste) e várias duplicações. A memorização depende da frequência relativa ao tamanho do corpus
   (diluição), e o que só aparece no começo é esquecido. *Nosso:* escala bem menor, mas mede o tempo, liga ao ótimo de
   validação e intervém. A diluição concorda com o nosso β > 0.
9. **Carlini et al. 2023, Quantifying Memorization Across Neural Language Models (ICLR).** A memorização no modelo
   final cresce em log-linear com tamanho, duplicatas e contexto. *Nosso:* mede o tempo até memorizar, não a fração no
   fim, e a dose em cópias por época.
10. **Nguyen, Norman e Reddy 2026, Meta-memorization and memorization scaling laws in transformers (arXiv, nov/2026).**
    Sequências binárias aleatórias. Modelos maiores precisam de menos repetições, e a taxa de memorização cresce em lei
    de potência no tempo. *Nosso:* lei conjunta em dose, dados e modelo, com o ruído misturado a texto real e ligada à
    validação. É preprint recente que um revisor pode citar.
11. **Gekhman et al. 2024 (EMNLP).** As Unknown são ajustadas mais devagar e, quando aprendidas, aumentam a alucinação.
    Parada antecipada e filtrar as Unknown antes do treino reduzem o dano. *Nosso:* replica em Qwen2.5-0.5B e
    SmolLM2-1.7B, mede r e remove as Unknown no meio do treino a partir do mesmo estado.
12. **Kaplan et al. 2026, Why Fine-Tuning Encourages Hallucinations and How to Fix It (COLM).** No EntityQuestions, a
    acurácia nas perguntas conhecidas fora do treino cai uns 15 pontos assim que o modelo começa a aprender as Unknown.
    A solução proposta é autodestilação. Não há remoção no meio do treino (conferido no texto e nos apêndices).
    *Nosso:* a remoção como teste causal e a separação entre perda e conhecimento.
13. **Dang et al. 2026, KnownPatch (Findings ACL 2026).** Acrescentar uma fração pequena de Known no fim do treino
    reduz a alucinação causada por conhecimento novo; com 20%, chega perto do treino só com Known. *Nosso:* tira as
    Unknown em vez de só acrescentar Known. Atenção: o F-B completa as épocas com mais Known, então a recuperação
    mistura os dois efeitos (seção 3, risco 5).
14. **Lesci et al. 2024, Causal Estimation of Memorisation Profiles (ACL).** Define memorização como o efeito causal de
    treinar num exemplo sobre a previsão desse exemplo, estimado por diferença em diferenças nos checkpoints do Pythia.
    *Nosso:* o efeito causal é sobre a validação, não sobre o próprio exemplo, e vem de intervenção, não de estimador
    observacional.
15. **Zhang et al. 2023, Counterfactual Memorization in Neural Language Models (NeurIPS).** Memorização contrafactual
    pela diferença entre modelos treinados com e sem o documento. *Nosso:* o contrafactual é tirar o ruído no meio do
    treino, e a medida é a validação.

**Também relevantes, mais longe.** Arpit et al. 2017, Zhang et al. 2017 e Rolnick et al. 2017 (padrões antes de
ruído, em visão); Liu et al. 2020 (aprendizado inicial e depois memorização de rótulos ruidosos); Mallinar et al.
2022 (overfitting benigno, temperado ou catastrófico: nome útil para o desacoplamento); Jagielski et al. 2023 e Bordt
et al. 2025 (esquecimento do que foi visto cedo); Biderman et al. 2023 e Prashanth et al. 2025 (Pythia); Morris et
al. 2026 (capacidade de ~3,6 bits por parâmetro); Allen-Zhu e Li 2025 (capacidade, número de exposições e dano de
dados "lixo"); Lu et al. 2024 (leis de escala para memorizar fatos); Chudnovsky et al. 2026 (o dano da repetição
tem pico num número intermediário de repetições); Zucchet et al. 2025 (fatos e alucinação); Kang et al. 2025
(exemplos pouco familiares no fine-tuning); Liao et al. 2025 e Mousavi et al. 2026 (perda e perplexidade não
acompanham o conhecimento); Panwar et al. 2025 (memorização em rajadas guiada por padrões); Speicher et al. 2024
(cadeias aleatórias: fases de adivinhar e de memorizar); Duan et al. 2024 (memórias latentes); Eichin et al. 2026
(dinâmica por duplicação no Pythia); Sakarvadia et al. 2025 (TinyMem, ruído artificial em LMs pequenos); Li, Fan e
Zhou 2026 (grokking local no pré-treino); Chen et al. 2026 e Shin e Kim 2026 (no pré-treino com poucos dados, a
subida da validação depois do mínimo é atribuída à memorização).

## 3. Riscos

1. **"O Secret Sharer já mostrou que o canário é memorizado no ótimo de validação."** Resposta: foi uma observação
   com um canário, num LSTM, sem variar a dose. Nós mostramos que o momento depende da dose e troca de lado perto de 2
   cópias por época, com 3 tipos de ruído, 4 tamanhos e teste de equivalência. Citar o Secret Sharer na introdução
   como ponto de partida, sem esconder.
2. **"Tirumala et al. já mostraram memorização sem overfitting."** Resposta: eles medem texto natural, que tem padrão
   e ajuda a validação. A nossa pergunta é sobre dados sem padrão, e o resultado vai além: mesmo quando a memorização
   do ruído coincide com o overfitting, ela não o causa (B1).
3. **"Hernandez et al. 2022 já ligaram a memorização de dados repetidos ao dano."** Resposta: foi uma hipótese, sem
   intervenção, com texto natural repetido. O B testa a hipótese para dados sem padrão e não acha efeito. Dizer com
   clareza que o resultado não se estende a dados repetidos com padrão.
4. **"A lei de dose é óbvia: com α ≈ 1, memorizar pede um número fixo de exposições."** Resposta: concordar. O ponto
   não é o α, é o d* (onde a memorização cruza o ótimo) e a previsão registrada antes. Citar Huang et al. 2024 e
   Allen-Zhu e Li 2025, que já falam em número de exposições.
5. **"O F-B mistura duas coisas: tirar as Unknown e treinar mais nas Known."** É o risco mais concreto. Dang et al.
   2026 mostram que acrescentar Known no fim já reduz o dano. Como cada época do ramo é completada com mais Known, a
   recuperação de 76% a 102% pode vir em parte desse reforço. Resposta: (a) se houver tempo, um ramo de controle que
   mantém as Unknown e recebe as mesmas Known extras; (b) se não houver, declarar a limitação e descrever o F-B como
   "trocar Unknown por Known", não como "só remover".
6. **"O F (Unknown depois do ótimo, dano nas Known) replica Gekhman e Kaplan."** Resposta: sim, e o paper deve dizer
   isso. O novo no SFT é a remoção no meio do treino e a separação entre perda e conhecimento. Citar Mousavi et al.
   2026 e Liao et al. 2025, que já viram a perda descolar do conhecimento no pré-treino.
7. **"Modelos pequenos, multi-época e TinyStories não representam o pré-treino de LLMs."** Resposta: o W com
   FineWeb-Edu, o Pythia e o SFT em dois modelos. O regime multi-época voltou a importar no pré-treino com poucos dados
   (Muennighoff et al. 2023; Chen et al. 2026), em que a subida da validação depois do mínimo é atribuída à
   memorização. O nosso resultado fala direto com essa suposição.
8. **"Pré-registro com mudanças depois."** Os desvios (E-B, F-B, W, F2, a troca de média para mediana no E-B, a medida
   pós-hoc de conhecimento no B) estão datados. Separar no texto o que é confirmatório (A1, B1, C1, D1, E1) do que é
   exploratório, como em Reuver et al. 2024.
9. **"O ruído piora a PPL mínima, então faz mal."** Allen-Zhu e Li 2025 mostram que dados "lixo" reduzem a capacidade
   de guardar conhecimento. Resposta: o A2 mostra isso (PPL mínima ~6% maior com tokens e histórias embaralhadas). O
   ruído muda o nível da validação, não o momento nem a degradação. Dizer as duas coisas juntas.
10. **Trabalhos de 2026 ainda não indexados.** A busca cobriu até dezembro de 2026, mas preprints de novembro e
    dezembro podem ter escapado. Repetir uma busca rápida no arXiv em 3/jan, antes de submeter.

## 4. Enquadramento sugerido para a ACL

- **Pergunta em uma frase:** quando um LM memoriza o que não tem padrão (sequências aleatórias, fatos sem apoio), isso
  causa o overfitting ou só acontece junto?
- **Contribuição 1 (central): o teste de remoção.** Um teste causal simples, com controle positivo, que separa
  "memorizar junto com o overfitting" de "memorizar e por isso piorar". No pré-treino, o ruído é memorizado, mas
  tirá-lo não muda a degradação (desacoplamento). No SFT, tirar as Unknown recupera as Known. O mesmo teste dá
  respostas diferentes onde deve, e é isso que convence.
- **Contribuição 2: o momento depende da dose.** O que é visto uma vez por época é memorizado depois do ótimo de
  validação; o que se repete, antes. Isso concilia o Secret Sharer e o Tirumala: cada um está certo numa dose.
- **Contribuição 3: lei de dose com previsão registrada.** Destacar o d* e o acerto da previsão, não o α.
- **Contribuição 4 (a que mais interessa à ACL): a medida errada esconde o efeito.** No SFT, a perda de validação não
  vê a recuperação das Known. Para conhecimento factual, parar pela perda pode não bastar; é preciso medir
  conhecimento. Liga com Gekhman, Kaplan e Slack e Al Moubayed.
- **Rigor:** pré-registro e TOST como força do método, numa frase na introdução e num parágrafo no fim, sem vender
  como contribuição principal.
- **Evitar:** dizer que somos os primeiros a comparar memorização e ótimo de validação; chamar a lei de dose de
  surpreendente; pôr o Pythia como resultado principal.

## 5. Rascunho do Related Work (inglês)

**Memorization and generalization.** Deep networks fit simple patterns before noise (Arpit et al., 2017) and can fit
random labels outright (Zhang et al., 2017); with noisy labels, an early-learning phase precedes memorization of the
mislabeled examples (Liu et al., 2020), and pre-trained encoders show a similar sequence when fine-tuned on noisy
data (Tänzer et al., 2022). Some memorization is needed for the long tail (Feldman, 2020; Feldman and Zhang, 2020).
In language models, memorization grows with model size, duplication and context (Carlini et al., 2023; Kandpal et
al., 2022), larger models memorize more before validation perplexity rises (Tirumala et al., 2022), and memorization
can be defined counterfactually (Zhang et al., 2023) or estimated causally from checkpoints (Lesci et al., 2024).
Closest to our question, Carlini et al. (2019) observed that canary exposure stops growing at the test-loss minimum,
while Slack and Al Moubayed (2025) found that fine-tuned LLMs memorize before the validation optimum. We show that
which of these holds depends on dose, and we test causation rather than co-occurrence.

**Repetition and dose.** Repeating a small fraction of the data can cause double descent, which Hernandez et al.
(2022) attribute to memorizing the repeated subset. Controlled insertions show that memorization needs repeated
exposure (Huang et al., 2024), depends on frequency relative to corpus size (Wei et al., 2026), and fades as a power
law of training steps (Chang et al., 2024); larger models need fewer repetitions (Tirumala et al., 2022; Nguyen et
al., 2026). We fit a law for the time to memorize as a function of dose, data and model size, and test a
preregistered out-of-sample prediction of the dose at which memorization crosses the validation optimum.

**New knowledge in fine-tuning.** Unknown facts are fitted slowly and increase hallucination (Gekhman et al., 2024);
the damage appears as they are acquired (Kaplan et al., 2026) and shrinks when known examples are added late in
training (Dang et al., 2026). Loss is a poor proxy for factual knowledge in continual pre-training (Mousavi et al.,
2026). We remove unknown examples mid-training from the same state and show that the loss signal used for early
stopping misses the recovery.

**Preregistration.** Preregistration has been proposed for NLP (van Miltenburg et al., 2021; Søgaard et al., 2023)
but remains rare (Reuver et al., 2024); to our knowledge, this is the first preregistered study of memorization in
language models.

## 6. Referências conferidas

Formato: autores (ano). Título. Venue. Link. Todas foram conferidas na fonte indicada.

1. Allen-Zhu, Z., Li, Y. (2025). Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws. ICLR 2025. https://arxiv.org/abs/2404.05405
2. Arpit, D., Jastrzębski, S., Ballas, N., Krueger, D., Bengio, E., Kanwal, M. S., Maharaj, T., Fischer, A., Courville, A., Bengio, Y., Lacoste-Julien, S. (2017). A Closer Look at Memorization in Deep Networks. ICML 2017. https://arxiv.org/abs/1706.05394
3. Bertinetto, L., Henriques, J. F., Albanie, S., Paganini, M., Varol, G. (eds.) (2021). NeurIPS 2020 Workshop on Pre-registration in Machine Learning. PMLR 148. https://proceedings.mlr.press/v148/
4. Biderman, S., Prashanth, U. S., Sutawika, L., Schoelkopf, H., Anthony, Q., Purohit, S., Raff, E. (2023). Emergent and Predictable Memorization in Large Language Models. NeurIPS 2023. https://arxiv.org/abs/2304.11158
5. Bordt, S., Srinivas, S., Boreiko, V., von Luxburg, U. (2025). How Much Can We Forget about Data Contamination? ICML 2025, PMLR 267, 4998-5016. https://proceedings.mlr.press/v267/bordt25a.html
6. Carlini, N., Liu, C., Erlingsson, Ú., Kos, J., Song, D. (2019). The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks. USENIX Security 2019, 267-284. https://arxiv.org/abs/1802.08232
7. Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramèr, F., Zhang, C. (2023). Quantifying Memorization Across Neural Language Models. ICLR 2023. https://arxiv.org/abs/2202.07646
8. Chang, H., Park, J., Ye, S., Yang, S., Seo, Y., Chang, D.-S., Seo, M. (2024). How Do Large Language Models Acquire Factual Knowledge During Pretraining? NeurIPS 2024. https://arxiv.org/abs/2406.11813
9. Chen, M. K., Zhang, X., Bai, F., Hu, Z., Wang, Z. (2026). Demystifying Training-Time Augmentation for Data-Constrained Language Model Pretraining. arXiv:2606.16246. https://arxiv.org/abs/2606.16246
10. Chudnovsky, J., Kazdan, J., Levi, N., Schaeffer, R., Denisov-Blanch, Y., He, B., Donmez, M., Koyejo, S., Donoho, D. (2026). Internal Data Repetition Destroys Language Models. arXiv:2606.24998. https://arxiv.org/abs/2606.24998
11. Dang, R., Hu, P., Lai, Z., Gao, C., Zhang, M., Huang, S. (2026). Understanding New-Knowledge-Induced Factual Hallucinations in LLMs: Analysis and Interpretation. Findings of ACL 2026, 7219-7246. https://aclanthology.org/2026.findings-acl.358/
12. Duan, S., Khona, M., Iyer, A., Schaeffer, R., Fiete, I. R. (2024). Uncovering Latent Memories: Assessing Data Leakage and Memorization Patterns in Frontier AI Models. arXiv:2406.14549. https://arxiv.org/abs/2406.14549
13. Eichin, F., Mondorf, P., Mircea, A., Du, Y., Plank, B., Hedderich, M. A. (2026). Don't Forget! Decomposing the Training Dynamics of Memorization in Language Models. arXiv:2609.34933. https://arxiv.org/abs/2609.34933
14. Feldman, V. (2020). Does Learning Require Memorization? A Short Tale about a Long Tail. STOC 2020, 954-959. https://doi.org/10.1145/3357713.3384290
15. Feldman, V., Zhang, C. (2020). What Neural Networks Memorize and Why: Discovering the Long Tail via Influence Estimation. NeurIPS 2020. https://arxiv.org/abs/2008.03703
16. Gekhman, Z., Yona, G., Aharoni, R., Eyal, M., Feder, A., Reichart, R., Herzig, J. (2024). Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations? EMNLP 2024, 7765-7784. https://aclanthology.org/2024.emnlp-main.444/
17. Hernandez, D., Brown, T., Conerly, T., DasSarma, N., Drain, D., El-Showk, S., Elhage, N., Hatfield-Dodds, Z., Henighan, T., Hume, T., Johnston, S., Mann, B., Olah, C., Olsson, C., Amodei, D., Joseph, N., Kaplan, J., McCandlish, S. (2022). Scaling Laws and Interpretability of Learning from Repeated Data. arXiv:2205.10487. https://arxiv.org/abs/2205.10487
18. Huang, J., Yang, D., Potts, C. (2024). Demystifying Verbatim Memorization in Large Language Models. EMNLP 2024, 10711-10732. https://aclanthology.org/2024.emnlp-main.598/
19. Jagielski, M., Thakkar, O., Tramèr, F., Ippolito, D., Lee, K., Carlini, N., Wallace, E., Song, S., Thakurta, A., Papernot, N., Zhang, C. (2023). Measuring Forgetting of Memorized Training Examples. ICLR 2023. https://arxiv.org/abs/2207.00099
20. Kandpal, N., Wallace, E., Raffel, C. (2022). Deduplicating Training Data Mitigates Privacy Risks in Language Models. ICML 2022. https://arxiv.org/abs/2202.06539
21. Kang, K., Wallace, E., Tomlin, C., Kumar, A., Levine, S. (2025). Unfamiliar Finetuning Examples Control How Language Models Hallucinate. NAACL 2025, 3600-3612. https://doi.org/10.18653/v1/2025.naacl-long.183
22. Kaplan, G., Gekhman, Z., Zhu, Z., Rozner, L., Reif, Y., Swayamdipta, S., Hoiem, D., Schwartz, R. (2026). Why Fine-Tuning Encourages Hallucinations and How to Fix It. COLM 2026. https://arxiv.org/abs/2604.15574
23. Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., Carlini, N. (2022). Deduplicating Training Data Makes Language Models Better. ACL 2022, 8424-8445. https://aclanthology.org/2022.acl-long.577/
24. Lesci, P., Meister, C., Hofmann, T., Vlachos, A., Pimentel, T. (2024). Causal Estimation of Memorisation Profiles. ACL 2024, 15616-15635. https://aclanthology.org/2024.acl-long.834/
25. Li, Z., Fan, C., Zhou, T. (2026). Grokking in LLM Pretraining? Monitor Memorization-to-Generalization without Test. ICLR 2026. https://arxiv.org/abs/2506.21551
26. Liao, C., Xie, R., Sun, X., Sun, H., Kang, Z. (2025). Exploring Forgetting in Large Language Model Pre-Training. ACL 2025, 2112-2127. https://aclanthology.org/2025.acl-long.105/
27. Liu, S., Niles-Weed, J., Razavian, N., Fernandez-Granda, C. (2020). Early-Learning Regularization Prevents Memorization of Noisy Labels. NeurIPS 2020. https://arxiv.org/abs/2007.00151
28. Lu, X., Li, X., Cheng, Q., Ding, K., Huang, X., Qiu, X. (2024). Scaling Laws for Fact Memorization of Large Language Models. Findings of EMNLP 2024, 11263-11282. https://aclanthology.org/2024.findings-emnlp.658/
29. Mallinar, N., Simon, J., Abedsoltan, A., Pandit, P., Belkin, M., Nakkiran, P. (2022). Benign, Tempered, or Catastrophic: Toward a Refined Taxonomy of Overfitting. NeurIPS 2022, 1182-1195. https://arxiv.org/abs/2207.06569
30. Morris, J. X., Sitawarin, C., Guo, C., Kokhlikyan, N., Suh, G. E., Rush, A. M., Chaudhuri, K., Mahloujifar, S. (2026). How much can language models memorize? ICML 2026, PMLR 306, 90392-90411. https://proceedings.mlr.press/v306/morris26a.html (no arXiv, 2505.24832, o título é "How much do language models memorize?")
31. Mousavi, S. M., Alghisi, S., Riccardi, G. (2026). What Does Loss Optimization Actually Teach, If Anything? Knowledge Dynamics in Continual Pre-training of LLMs. arXiv:2601.03858. https://arxiv.org/abs/2601.03858
32. Muennighoff, N., Rush, A. M., Barak, B., Le Scao, T., Piktus, A., Tazi, N., Pyysalo, S., Wolf, T., Raffel, C. (2023). Scaling Data-Constrained Language Models. NeurIPS 2023. https://arxiv.org/abs/2305.16264
33. Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., Sutskever, I. (2020). Deep Double Descent: Where Bigger Models and More Data Hurt. ICLR 2020. https://arxiv.org/abs/1912.02292
34. Nguyen, A., Norman, K. A., Reddy, G. (2026). Meta-memorization and memorization scaling laws in transformers. arXiv:2611.01564. https://arxiv.org/abs/2611.01564
35. Panwar, M., Weiss, G., Goyal, N., Bosselut, A. (2025). For Better or for Worse, Transformers Seek Patterns for Memorization. NeurIPS 2025. https://neurips.cc/virtual/2025/poster/119570 (ID do arXiv não conferido)
36. Power, A., Burda, Y., Edwards, H., Babuschkin, I., Misra, V. (2022). Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets. arXiv:2201.02177. https://arxiv.org/abs/2201.02177
37. Prashanth, U. S., Deng, A., O'Brien, K., S V, J., Khan, M. A., Borkar, J., Choquette-Choo, C. A., Fuehne, J. R., Biderman, S., Ke, T., Lee, K., Saphra, N. (2025). Recite, Reconstruct, Recollect: Memorization in LMs as a Multifaceted Phenomenon. ICLR 2025. https://arxiv.org/abs/2406.17746
38. Prechelt, L. (1998). Early Stopping - But When? In: Neural Networks: Tricks of the Trade, LNCS 1524, 55-69. https://doi.org/10.1007/3-540-49430-8_3
39. Reuver, M., Verberne, S., Fokkens, A. (2024). Investigating the Robustness of Modelling Decisions for Few-Shot Cross-Topic Stance Detection: A Preregistered Study. LREC-COLING 2024, 9245-9260. https://arxiv.org/abs/2404.03987
40. Rolnick, D., Veit, A., Belongie, S., Shavit, N. (2017). Deep Learning is Robust to Massive Label Noise. arXiv:1705.10694. https://arxiv.org/abs/1705.10694
41. Sakarvadia, M., Ajith, A., Khan, A., Hudson, N., Geniesse, C., Chard, K., Yang, Y., Foster, I., Mahoney, M. W. (2025). Mitigating Memorization in Language Models. ICLR 2025. https://arxiv.org/abs/2410.02159
42. Shin, W., Kim, J. (2026). Benefit and Cost of Random-Token Replacement under Repeated Data: A Known-Entropy Decomposition and Evidence from Ten Real Corpora. arXiv:2610.27590. https://arxiv.org/abs/2610.27590
43. Slack, D. L., Al Moubayed, N. (2025). Early Detection and Reduction of Memorization for Domain Adaptation and Instruction Tuning. TACL 13, 1459-1473. https://aclanthology.org/2025.tacl-1.66/
44. Søgaard, A., Hershcovich, D., de Lhoneux, M. (2023). A Two-Sided Discussion of Preregistration of NLP Research. EACL 2023, 83-93. https://doi.org/10.18653/v1/2023.eacl-main.6
45. Speicher, T., Khan, M. A., Wu, Q., Nanda, V., Das, S., Ghosh, B., Gummadi, K. P., Terzi, E. (2024). Understanding Memorisation in LLMs: Dynamics, Influencing Factors, and Implications. arXiv:2407.19262. https://arxiv.org/abs/2407.19262
46. Tänzer, M., Ruder, S., Rei, M. (2022). Memorisation versus Generalisation in Pre-trained Language Models. ACL 2022, 7564-7578. https://aclanthology.org/2022.acl-long.521/
47. Tirumala, K., Markosyan, A. H., Zettlemoyer, L., Aghajanyan, A. (2022). Memorization Without Overfitting: Analyzing the Training Dynamics of Large Language Models. NeurIPS 2022. https://arxiv.org/abs/2205.10770
48. Vaccaro, M. (2026). Preregistration for Experiments with AI Agents. ICML 2026 (position paper). https://arxiv.org/abs/2606.11217
49. van Miltenburg, E., van der Lee, C., Krahmer, E. (2021). Preregistering NLP Research. NAACL 2021, 613-623. https://aclanthology.org/2021.naacl-main.51/
50. Wei, J. T.-Z., Godbole, A., Khan, M. A., Wang, R., Zhu, X., Flemings, J., Kashyap, N., Gummadi, K. P., Neiswanger, W., Jia, R. (2026). Hubble: a Model Suite to Advance the Study of LLM Memorization. ICLR 2026. https://arxiv.org/abs/2510.19811
51. Zhang, C., Bengio, S., Hardt, M., Recht, B., Vinyals, O. (2017). Understanding Deep Learning Requires Rethinking Generalization. ICLR 2017. https://arxiv.org/abs/1611.03530
52. Zhang, C., Ippolito, D., Lee, K., Jagielski, M., Tramèr, F., Carlini, N. (2023). Counterfactual Memorization in Neural Language Models. NeurIPS 2023. https://arxiv.org/abs/2112.12938
53. Zucchet, N., Bornschein, J., Chan, S., Lampinen, A., Pascanu, R., De, S. (2025). How do language models learn facts? Dynamics, curricula and hallucinations. COLM 2025. https://arxiv.org/abs/2503.21676

**Não conferido na fonte (fica fora até conferir):** Ghosal et al. 2024 (Understanding Finetuning for Factual
Knowledge Extraction, ICML 2024), que a busca indicou como relacionado ao SFT com fatos pouco conhecidos, e Kandpal et
al. 2023 (Large Language Models Struggle to Learn Long-Tail Knowledge, ICML 2023), cuja venue foi vista mas a lista
de autores não.
