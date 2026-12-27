#!/bin/bash
# Panorama da fila da v2, rodado no nó dos workers num passo sem GPU.
# Uso: bash slurm/dgx/panorama.sh [job] [--janela 60]
set -u
JOB=${1:-40036}
shift || true
squeue -u "$USER" -h -o "== job %i %j %T %N %b %M %r"
srun --jobid="$JOB" --overlap -n1 --gres=gpu:0 bash -c \
  "source ~/overfitting_language_models/slurm/dgx/env.sh; cd \$REPO; \$PY slurm/dgx/panorama.py $*" 2>&1 \
  | grep -v -e Warning -e "^srun:"
