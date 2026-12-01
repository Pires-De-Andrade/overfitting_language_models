# Testes extras (30/11)
Escolhas do piloto: {'lr': 0.0008, 'E': 8, 'primary': 'dup1', 'sft_lr': 3e-05, 'grok_epochs': 50000}. ε = log10 1,5 = 0.176. r = log10(t_mem / t_val); r > 0: memoriza depois do melhor ponto de validação.

## A. Tamanho dos dados e regularização (pré-treino)
Cada linha: 3 seeds. Se o padrão (dup1 > 0, dup4/dup16 < 0) se repete em 20M, ele não depende do tamanho dos dados.

| dados | regularização | canário | n | média | IC 90% | TOST |
|---|---|---|---|---|---|---|
| 20M | com | 1×/época | 0 |  |  | n < 2 |
| 20M | com | 4×/época | 3 | -0.43 | [-0.546; -0.314] | diferente |
| 20M | com | 16×/época | 3 | -0.911 | [-1.075; -0.747] | diferente |
| 20M | sem | 1×/época | 3 | 0.749 | [0.609; 0.889] | diferente |
| 20M | sem | 4×/época | 3 | -0.223 | [-0.228; -0.219] | diferente |
| 20M | sem | 16×/época | 3 | -0.628 | [-0.666; -0.590] | diferente |
| 5M | com | 1×/época | 3 | 0.267 | [0.217; 0.318] | diferente |
| 5M | com | 4×/época | 3 | -0.278 | [-0.292; -0.265] | diferente |
| 5M | com | 16×/época | 3 | -0.602 | [-0.649; -0.555] | diferente |
| 5M | sem | 1×/época | 3 | 0.271 | [0.209; 0.333] | diferente |
| 5M | sem | 4×/época | 3 | -0.21 | [-0.222; -0.198] | diferente |
| 5M | sem | 16×/época | 3 | -0.461 | [-0.491; -0.432] | diferente |

## C. Modelo ~4× maior (12 camadas, d_model 768, LR 4e-4), 5M sem reg., seeds 2-4
Mesmas seeds e dados do modelo base. Se o sinal de r em cada dose se mantém, a conclusão não é artefato do tamanho do modelo.

| canário | modelo | n | média | IC 90% | TOST |
|---|---|---|---|---|---|
| 1×/época | base (~25M) | 3 | 0.271 | [0.209; 0.333] | diferente |
| 1×/época | grande (~85M) | 3 | 0.125 | [0.088; 0.161] | equivalente |
| 4×/época | base (~25M) | 3 | -0.21 | [-0.222; -0.198] | diferente |
| 4×/época | grande (~85M) | 3 | -0.25 | [-0.272; -0.229] | diferente |
| 16×/época | base (~25M) | 3 | -0.461 | [-0.491; -0.432] | diferente |
| 16×/época | grande (~85M) | 3 | -0.503 | [-0.503; -0.503] | diferente |

| run | PPL mín. | K extraível | t_val | divergiu |
|---|---|---|---|---|
| pt_5M_sem_E8_lr0.0004_s2_big | 5.994 | 0.942 | 8.75 | False |
| pt_5M_sem_E8_lr0.0004_s3_big | 5.989 | 0.935 | 8.75 | False |
| pt_5M_sem_E8_lr0.0004_s4_big | 5.966 | 0.943 | 8.75 | False |

## D. Dose de 2 cópias por época (5M sem reg., seeds 2-4)
dup1, dup4 e dup16 vêm da grade (mesmas seeds); dup2 vem do mundo em que os 100 canários de dup1 passam a 2 cópias.

| cópias por época | fonte | n | média | IC 90% | TOST |
|---|---|---|---|---|---|
| 1 | grade | 3 | 0.271 | [0.209; 0.333] | diferente |
| 2 | D (mundo dup2) | 3 | -0.021 | [-0.033; -0.008] | equivalente |
| 4 | grade | 3 | -0.21 | [-0.222; -0.198] | diferente |
| 16 | grade | 3 | -0.461 | [-0.491; -0.432] | diferente |

r cruza o zero perto de **1.9 cópias por época** (interpolação em log₂ da dose).

## B. SFT com 27 runs (cada fração de U a partir de 9 origens)
As 27 não são independentes (cada origem aparece em 3 frações); a linha 'média por origem' é a versão conservadora (n = 9).

| conjunto | n | média | IC 90% | TOST |
|---|---|---|---|---|
| grade (como no relatório) | 9 | 0.048 | [-0.183; 0.279] | inconclusivo |
| grade + extras | 27 | 0.038 | [-0.081; 0.156] | equivalente |
| média por origem (sem repetir origem) | 9 | 0.038 | [-0.075; 0.150] | equivalente |
| grade + extras, ε = log10 1,25× | 27 | 0.038 | [-0.081; 0.156] | inconclusivo |
| grade + extras, ε = log10 1,5× | 27 | 0.038 | [-0.081; 0.156] | equivalente |
| grade + extras, ε = log10 2× | 27 | 0.038 | [-0.081; 0.156] | equivalente |
| modelo grande, 50% de U (C) | 3 | 0.112 | [0.076; 0.149] | equivalente |

- **H2a** (K ajustado antes de U): 27/27, p = 0.0000
- **H2b** (queda em K_val × fração de U): inclinação 0.085, IC 90% [0.029; 0.141] → queda cresce com U
