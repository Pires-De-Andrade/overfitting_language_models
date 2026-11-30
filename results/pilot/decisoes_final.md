| Escolha | Valor | Evidência | Situação |
|---|---|---|---|
| P0 fumaça | ok | pré-treino 10 ép. + avaliação + SFT 2 ép. + grokking 1k ép. rodaram | ok |
| LR | 0.0008 | 0.0002: PPLmin 6.470; 0.0004: PPLmin 6.225; 0.0008: PPLmin 5.996; melhor 5.996, limite +2% → elegíveis ['0.0008'] | ok |
| E | 8 | E=1: 13.9%; E=2: 56.5%; E=4: 76.3%; E=8: 87.6%; E=16: 94.9% | ok |
| Canários inofensivos | True | |sem canários − seed 0| = 0.010; |seed 1 − seed 0| = 0.039 | ok |
| Validação sobe | True | UP₂ encontrou t_val: 5M em 8.75, 20M em 8.75 | ok |
| Canário primário | dup1 | dup1: máx 80.0%; dup4: máx 98.0%; dup16: máx 100.0% | ok |
| Aquecimento não distorce | True | aquecimento termina na época 2.63; t_val 5M = 8.75, t_mem 5M = 14.0, t_val 20M = 8.75 | ok |
| LR do SFT | 3e-05 | EM máxima em U_train (perguntas do SFT) com LR 3e-5: 100.0% | ok |
| SFT: pico em K_val | True | EM máx. em K_val 51.4% na época 4.25; no fim 38.6% | ok |
| Orçamento do grokking | 50000 | WD 0,3: val ≥ 99% na época 30700, val ≥ 99% na época 39100, val ≥ 99% na época 14500 | ok |
| Grokking com ruído | False | WD 1: val ≥ 99% em None; pares ruidosos > 50% ajustados em 107.0 | **FALHOU** |
