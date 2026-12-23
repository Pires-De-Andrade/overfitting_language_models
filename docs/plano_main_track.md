# Plano: do relatório atual a um paper de main track (ICML / NeurIPS / ICLR)

*Versão de 23/12/2026. Para a equipe do projeto.*

## 0. Onde estamos e o que falta

O repositório já tem um desenho cuidadoso:
- regras de decisão codificadas, TOST e controle negativo (grokking);
- um achado claro: memorizar ruído vem antes ou depois de t_val conforme a dose, com virada em ~2 cópias por época.

Para o main track, os revisores vão cobrar cinco coisas:

| # | Lacuna | Por que pesa | Como fechar |
|---|---|---|---|
| L1 | **Falta o vínculo causal no pré-treino.** Os canários são ~0,06% dos tokens, não mudam a PPL, e t_val é sempre 8,75 | Do jeito que está, r mede "quando o canário é memorizado" contra um relógio fixo. A pergunta do paper ("o overfitting começa quando o ruído é memorizado?") fica sem resposta | Exp. A (fração de ruído) e Exp. B (remoção contrafactual) |
| L2 | Escala pequena: 25M e 85M, com LR confundido com tamanho | Parece "brinquedo" | Exp. C (escada de tamanhos com LR ajustado) e Exp. F (modelos reais) |
| L3 | 3 seeds, limiar fixo de 50% e o achado principal exploratório | Estatística frágil | 5 seeds, análise por exemplo (sobrevivência) e **pré-registro público no OSF antes de rodar** |
| L4 | Não há modelo explicativo para o ponto de virada | Main track quer uma lei ou um mecanismo, não só uma tabela | Exp. D (lei de dose com previsão fora da amostra) |
| L5 | Só há controle negativo | Falta mostrar que o diagnóstico r ≈ 0 aparece quando ele deveria aparecer | Exp. E (controle positivo: rótulos ruidosos) |

## 1. Nova pergunta e nova tese

> **"Memorizar dados sem padrão marca o início do overfitting em LMs?"**
> Tese provável: *depende da dose e da fração.* Ruído raro é memorizado depois do ponto ótimo e não o causa.
> Ruído repetido é memorizado antes e também não o causa. Ruído só **desloca** o ponto ótimo quando passa de uma
> fração crítica dos tokens. Damos uma lei para t_mem(dose, dados, tamanho) que prevê o ponto de virada.

O Exp. A decide qual das duas leituras vale. As duas rendem um paper:
- **(i) A fração de ruído move t_val:** o ruído causa overfitting, e a fração crítica passa a ser o resultado central.
- **(ii) Não move:** memorizar ruído e overfitting estão desacoplados em LMs. É um resultado negativo forte, e o
  ICML 2027 tem o tipo de contribuição "Negative Results".

## 2. Experimentos

Base: GPT-NeoX de 25M, TinyStories 5M, E = 8, LR 8e-4, sem regularização, **5 seeds (2–6)**. As seeds 0 e 1
continuam reservadas ao piloto.

### A. Fração de ruído (causal), a prioridade máxima
- O ruído é uma fração ρ dos tokens de treino: ρ ∈ {0, 0,3%, 1%, 3%, 10%, 30%}.
- O ruído é repetido d ∈ {1, 4, 16} vezes por época, com os tokens de ruído totais fixos para cada ρ. Assim, d maior
  significa menos sequências únicas.
- Três tipos de ruído:
  1. tokens aleatórios, como hoje;
  2. histórias embaralhadas no nível de token, que preservam os unigramas;
  3. biografias de pessoas inventadas com atributos aleatórios, ou seja, "fatos" sem padrão.
- **Medidas:**
  - t_val na validação limpa;
  - t_mem do ruído;
  - **Δt_val(ρ) = t_val(ρ) − t_val(0)**;
  - PPL mínima em função de ρ.
- **Teste central:** a inclinação de log t_val contra ρ, e se t_val acompanha t_mem quando ρ é grande.
- Custo: ~16 condições × 5 seeds × ~15 min ≈ **20 GPU-h**.

### B. Remoção contrafactual
- Rodar a partir do checkpoint em t_mem (ou em 0,5·t_val) com o ruído removido dali em diante, e comparar com a
  continuação que mantém o ruído.
- Se a curva de validação não muda, memorizar o ruído não causa a degradação. Esse é o teste causal mais limpo.
- Rodar para ρ ∈ {1%, 10%} e d ∈ {1, 16}, com 5 seeds: **~10 GPU-h**.

### C. Escada de tamanho e de dados (fecha L2)
- **Tamanhos** ~6M, 25M, 85M e ~300M, com **varredura de LR por tamanho** (3 LRs × 2 seeds de piloto), o que desfaz
  a confusão entre tamanho e LR.
- **Dados** 5M, 20M e 80M tokens. O orçamento pode cair para 30 épocas, já que t_val acontece por volta da época 9.
- As doses d ∈ {1, 2, 4, 16} ficam em ρ fixo (1%).
- Custo dominado pelo modelo de 300M (~2 h por run): **~120–150 GPU-h**.

### D. Lei de dose e previsão fora da amostra (fecha L4)
- Ajustar t_mem ∝ d^(−α) · N^β · P^(−γ), com N = dados e P = parâmetros.
- O ponto de virada sai de d\* = (t_mem(1) / t_val)^(1/α).
- **Antes de rodar**, registrar no OSF a previsão de d\* para 2 condições que ficaram de fora do ajuste (por exemplo,
  dados de 40M e modelo de 150M). Depois, rodar e conferir. Uma previsão pré-registrada que se confirma é o que
  mais convence revisor de main track.
- Custo: só análise, mais **~15 GPU-h** para as condições de teste.

### E. Controle positivo (fecha L5)
- CIFAR-10 com 20% e 40% de rótulos ruidosos e ResNet-18, onde se sabe que memorizar o ruído coincide com a queda
  da validação (Arpit et al. 2017). O esperado é r ≈ 0.
- O diagnóstico fica fechado nos dois lados: negativo com o grokking (r ≪ 0) e positivo com rótulos ruidosos (r ≈ 0).
- Custo: **~5 GPU-h**.

### F. Validação em modelos reais (fecha L2, opcional mas forte)
- **Pythia:** os checkpoints e os dados de memorização são públicos. Medir o tempo de memorização de sequências da
  Pile em função do número de duplicatas. A pergunta é se o expoente α do Exp. D aparece em escala real (Pythia de
  160M a 1,4B). O custo é só inferência.
- **SFT real:** repetir o desenho de Gekhman et al. (EntityQuestions, fatos conhecidos e desconhecidos) com um
  modelo aberto de 0,5B a 1B. Isso mostra que o r ≈ 0 do SFT se mantém fora do mundo sintético.
- Custo: **~20–30 GPU-h**.

### O que já existe e vai para o apêndice
A grade atual (69 runs), os testes extras, o grokking, o E1 e a sensibilidade.

## 3. Mudanças de método e de estatística

1. **t_mem por exemplo:** hoje `evaluate.py` agrega `canario_ajustado` por nível. É preciso salvar a EM e a perda
   **por canário** em cada checkpoint.
2. **Análise de sobrevivência:** usar Kaplan–Meier e um modelo de Cox para o tempo de memorização de cada exemplo,
   com covariáveis de dose, ρ, N e P. Isso substitui o limiar arbitrário de 50% e trata a censura direito.
3. **Memorização contra o "canário fantasma":** além da EM, usar o gap de perda entre exemplos treinados e
   fantasmas, no estilo da exposure de Carlini et al. (2019), como medida contínua.
4. **Modelos mistos:** usar `r ~ condição + (1|seed)` em vez de juntar condições num t-test. O que juntar condições
   faz hoje: as runs de 20M puxam a média para +0,43.
5. **Pré-registro real:** antes de rodar A–D, subir no OSF as hipóteses, o ε, as regras e as previsões de d\*,
   com data e hora públicas.
6. **5 seeds** em todas as condições principais, com correção para comparações múltiplas (Holm) nos testes
   confirmatórios.

## 4. Mudanças de código (estimativa: 3–4 dias)

| Arquivo | Mudança |
|---|---|
| `world.py` / `configs/world.yaml` | Gerar ruído por fração ρ e por tipo (tokens, histórias embaralhadas, bios aleatórias) |
| `data.py` | Empacotar o ruído por fração e permitir desligar o ruído a partir de uma época (Exp. B) |
| `evaluate.py` | Salvar métricas por exemplo e a perda de validação por domínio (histórias e bios) |
| `model.py` / `configs/` | Tamanhos de 6M e 300M |
| `analysis.py` | Sobrevivência (lifelines), modelos mistos (statsmodels), ajuste da lei de dose e previsão de d\* |
| novo `memgen/positive_control.py` | CIFAR-10 com rótulos ruidosos |
| novo `scripts/pythia_memo.py` | Análise de memorização × duplicação no Pythia |
| `tests/` | Testes para cada peça nova, como já é feito hoje |

## 5. Orçamento

~200–250 GPU-h em L40S. Com 4 GPUs, isso dá **~3 dias de relógio** de execução pura, ou ~1 semana contando a fila
e as reexecuções.

## 6. Calendário e decisão de venue

**Realismo:** o prazo do ICML 2027 é **22/jan/2027** (resumo em 14/jan), a ~30 dias e com as festas no meio.
O plano completo não cabe. Há duas trilhas:

### Trilha 1: tentativa no ICML 2027 (só se o go/no-go passar)
| Data | Entrega |
|---|---|
| 23–30/dez | Código das seções 3 e 4 (A, B e métricas por exemplo). Pré-registro no OSF |
| 31/dez | Conta no OpenReview para todos os autores. Conferir quem pode ser revisor recíproco |
| 2–6/jan | Rodar A e B (25M, 5 seeds) e E |
| **7/jan: go/no-go** | Se A ou B tiverem dado um resultado claro, numa das duas leituras, seguir. Senão, ir para a Trilha 2 |
| 7–12/jan | C reduzido: 6M, 25M e 85M com LR ajustado, sem o 300M. Ajuste de D |
| **14/jan** | Resumo |
| 8–21/jan | Escrita (8 páginas mais apêndice) |
| **22/jan** | Submissão |

### Trilha 2: plano completo (recomendada)
| Quando | Entrega |
|---|---|
| Jan 2027 | Código, pré-registro no OSF, A, B e E |
| Fev 2027 | C completo com 300M e 80M tokens, e o ajuste de D |
| Mar 2027 | Previsão fora da amostra de D e F (Pythia e SFT real) |
| Abr – mai 2027 | Escrita, revisão interna e submissão ao **NeurIPS 2027** (prazo ainda não anunciado; pelo histórico, meados de maio) |
| Paralelo | Versão curta para um workshop do ICML 2027 (Rio, 5 e 6 de agosto), não-arquival |
| Plano B | ICLR 2028 (pelo histórico, fim de setembro), ou TMLR |

## 7. Riscos

| Risco | Mitigação |
|---|---|
| Mesmo com ρ = 30%, t_val não se mexe | Vira a leitura (ii), de desacoplamento, que é um resultado negativo publicável. O Exp. B reforça |
| O modelo de 300M não cabe no tempo | Parar em 85M a 150M e compensar com o Pythia (Exp. F) |
| A lei de dose não prevê bem fora da amostra | Reportar com honestidade e apresentar como lei descritiva |
| Novidade questionada (Tirumala 2022; Carlini 2023; Hernandez et al. 2022, sobre dados repetidos; Biderman 2023, sobre memorização no Pythia) | Seção de trabalhos relacionados que deixe explícito que somos os primeiros a medir a **relação temporal** entre memorização de ruído e o ponto ótimo de validação, com intervenção causal |
| Ninguém da equipe é elegível como revisor recíproco no ICML | Só uma submissão desse tipo por autor é permitida, o que basta para nós |

## 8. Divisão sugerida

- **Pessoa 1:** código de ruído e remoção (A e B), mais o pré-registro.
- **Pessoa 2:** escada de tamanhos e LR (C), além da infraestrutura do Slurm.
- **Pessoa 3:** análise (sobrevivência, modelos mistos e lei de dose), controle positivo (E) e Pythia (F).
- **Todos:** escrita a partir de 1/3 do cronograma, começando pela introdução e pelas figuras-chave.
