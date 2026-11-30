# Análises de sensibilidade (H0)

| variante | teste | n | estimativa | IC 90% | decisão |
|---|---|---|---|---|---|
| principal | H0 pré-treino | 9 | 0.429 | [0.278; 0.581] | diferente |
| principal | H0 SFT | 9 | 0.048 | [-0.183; 0.279] | inconclusivo |
| principal | H0 pré − SFT | 18 | 0.381 | [0.119; 0.643] | inconclusivo |
| limiar 30% | H0 pré-treino | 9 | 0.261 | [0.195; 0.328] | diferente |
| limiar 30% | H0 SFT | 9 | -0.003 | [-0.233; 0.227] | inconclusivo |
| limiar 30% | H0 pré − SFT | 18 | 0.264 | [0.029; 0.499] | inconclusivo |
| limiar 70% | H0 pré-treino | 6 | 0.478 | [0.373; 0.583] | diferente |
| limiar 70% | H0 SFT | 9 | 0.096 | [-0.137; 0.328] | inconclusivo |
| limiar 70% | H0 pré − SFT | 15 | 0.382 | [0.138; 0.626] | inconclusivo |
| t_val = mínimo global | H0 pré-treino | 9 | 0.420 | [0.265; 0.576] | diferente |
| t_val = mínimo global | H0 SFT | 9 | 0.048 | [-0.183; 0.279] | inconclusivo |
| t_val = mínimo global | H0 pré − SFT | 18 | 0.372 | [0.109; 0.636] | inconclusivo |
| canário dup4 | H0 pré-treino | 12 | -0.285 | [-0.335; -0.236] | diferente |
| canário dup4 | H0 SFT | 9 | 0.048 | [-0.183; 0.279] | inconclusivo |
| canário dup4 | H0 pré − SFT | 21 | -0.333 | [-0.567; -0.099] | inconclusivo |
| canário dup16 | H0 pré-treino | 12 | -0.651 | [-0.742; -0.559] | diferente |
| canário dup16 | H0 SFT | 9 | 0.048 | [-0.183; 0.279] | inconclusivo |
| canário dup16 | H0 pré − SFT | 21 | -0.699 | [-0.940; -0.457] | diferente |
| censurados com t = T | H0 pré-treino | 12 | 0.423 | [0.313; 0.532] | diferente |
| censurados com t = T | H0 SFT | 9 | 0.048 | [-0.183; 0.279] | inconclusivo |
| censurados com t = T | H0 pré − SFT | 21 | 0.375 | [0.128; 0.621] | inconclusivo |
| ε = log10 1,25× | H0 pré-treino | 9 | 0.429 | [0.278; 0.581] | diferente |
| ε = log10 1,25× | H0 SFT | 9 | 0.048 | [-0.183; 0.279] | inconclusivo |
| ε = log10 1,25× | H0 pré − SFT | 18 | 0.381 | [0.119; 0.643] | diferente |
| ε = log10 2× | H0 pré-treino | 9 | 0.429 | [0.278; 0.581] | inconclusivo |
| ε = log10 2× | H0 SFT | 9 | 0.048 | [-0.183; 0.279] | equivalente |
| ε = log10 2× | H0 pré − SFT | 18 | 0.381 | [0.119; 0.643] | inconclusivo |
| IC bootstrap | H0 pré-treino | 9 | 0.429 | [0.312; 0.556] | diferente |
| IC bootstrap | H0 SFT | 9 | 0.048 | [-0.199; 0.178] | inconclusivo |
| IC bootstrap | H0 pré − SFT | 18 | 0.381 | [0.119; 0.643] | inconclusivo |
| grokking treino ≥ 99% | H3 r_grok (todos os WD > 0) | 16 | -1.610 | [-1.860; -1.360] | r_grok ≪ −ε |
