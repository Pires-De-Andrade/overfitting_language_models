# Trava do pré-registro

A fila do cluster (slurm/dgx/worker.py) só libera os experimentos confirmatórios quando estes arquivos
existem e não estão vazios:

| Arquivo | Libera | Conteúdo |
|---|---|---|
| `prereg/OSF_URL` | A, B, C e o ajuste do D | link do registro no OSF de `docs/preregistro_v2.md` |
| `prereg/OSF_URL_D` | os runs de teste do D | link do registro no OSF de `prereg/D_previsoes.json` |

Passos:
1. Conferir `docs/preregistro_v2.md` (e a tradução `docs/preregistration_v2_en.md`) e fazer o commit
   (o hash do commit vai no registro).
2. `sha256sum docs/preregistro_v2.md docs/preregistration_v2_en.md` e criar o registro no OSF
   (Open-Ended Registration) com os dois arquivos, os hashes e o commit.
3. `echo "<link do OSF>" > prereg/OSF_URL`. A fila começa os runs do A em até 1 minuto.
4. Depois do C, a tarefa `D_fit` grava `prereg/D_previsoes.json` e `prereg/D_previsoes.sha256`.
   Subir no OSF e gravar o link em `prereg/OSF_URL_D`.

Os pilotos (seeds 0 e 1), o controle positivo (E) e os modelos reais (F) não dependem da trava.
