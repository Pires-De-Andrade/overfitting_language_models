#!/bin/bash
# Job persistente: prepara o nó (venv e mundo de dados no /raid local) e roda o executor da fila em
# laço. O job nunca termina sozinho, para não devolver as GPUs ao cluster; para trocar o código do
# executor, crie shared/control/restart_<jobid> (ele espera as tarefas e reinicia com o código novo).
# Uso: sbatch -p h100n2 --gres=gpu:2 slurm/dgx/worker.sh
#SBATCH --job-name=mg-worker
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --output=/home/%u/overfitting_language_models/shared/logs/worker_%j.log
source $HOME/overfitting_language_models/slurm/dgx/env.sh
echo "[$(date '+%F %T')] job $SLURM_JOB_ID em $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
nvidia-smi -L
(cd "$REPO" && $HOME/.local/bin/uv sync --frozen -q) || { echo "uv sync falhou"; sleep 600; }
if [ ! -f "$NODE_ROOT/data/world/manifest.json" ]; then
    echo "[$(date '+%F %T')] construindo o mundo de dados em $NODE_ROOT/data/world"
    $PY -m memgen.world configs/world.yaml > "$SHARED/logs/world_$(hostname).log" 2>&1 || echo "mundo FALHOU"
fi
cp -f "$NODE_ROOT/data/world/manifest.json" "$SHARED/worlds/$(hostname).json" 2>/dev/null

WPID=""
trap 'echo "[$(date +%T)] USR1 recebido (fim do job em 5 min)"; [ -n "$WPID" ] && kill -USR1 $WPID' USR1
while true; do
    $PY $REPO/slurm/dgx/worker.py &
    WPID=$!
    wait $WPID; rc=$?
    while kill -0 $WPID 2>/dev/null; do wait $WPID; rc=$?; done   # wait volta cedo quando chega um sinal
    echo "[$(date '+%F %T')] executor saiu (código $rc); reiniciando em 20 s"
    sleep 20
done
