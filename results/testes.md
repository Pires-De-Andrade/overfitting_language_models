# Testes pré-registrados

Escolhas do piloto: {"lr": 0.0008, "E": 8, "primary": "dup1", "sft_lr": 3e-05, "grok_epochs": 50000}

| teste | n | estimativa | IC 90% | p (unilateral) | decisão | extra |
|---|---|---|---|---|---|---|
| H0 pré-treino | 9 | 0.429 | [0.278; 0.581] |  | diferente |  |
| H0 SFT | 9 | 0.048 | [-0.183; 0.279] |  | inconclusivo |  |
| H0 pré − SFT | 18 | 0.381 | [0.119; 0.643] |  | inconclusivo |  |
| H1 direção | 9 | 9/9 |  | 0.002 | apoia a H1 (t_mem > t_val) |  |
| H1 ordem (t_K < t_mem) | 9 | 9/9 |  | 0.002 | biografias antes dos canários |  |
| H1 regularização (t_mem com > sem) | 3 | 3/3 |  | 0.125 | inconclusivo | ΔPPLmin médio (com − sem) = -0.619 |
| H2a (K antes de U) | 9 | 9/9 |  | 0.002 | U ajustado depois de K |  |
| H2b (queda em K_val × fração de U) | 9 | 0.102 | [-0.020; 0.223] |  | inconclusivo |  |
| H2c (K_final em t_val > no fim) | 9 | 9/9 |  | 0.002 | parar em t_val preserva K |  |
| H3 r_grok, WD 0.1 | 4 | -2.130 | [-2.579; -1.681] |  | r_grok ≪ −ε | |r| médio 2.13; 2 sem grokking |
| H3 r_grok, WD 0.3 | 6 | -1.898 | [-2.321; -1.475] |  | r_grok ≪ −ε | |r| médio 1.90; 0 sem grokking |
| H3 r_grok, WD 1 | 6 | -1.342 | [-1.758; -0.925] |  | r_grok ≪ −ε | |r| médio 1.34; 0 sem grokking |
| H3 WD = 0 sem grokking | 6 | 6/6 |  |  | descritivo |  |
| E1 (t_val − último) | 3 | Δt_mem -2.25, -2.25, -2.00; Δqueda em K_val +0.041, +0.107, +0.083 |  |  | descritivo |  |
