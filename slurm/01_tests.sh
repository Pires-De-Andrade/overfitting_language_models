#!/bin/bash
#SBATCH --job-name=mg-tests
#SBATCH --partition=ovx01
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/raid/%u/projetos/overfitting_language_models/logs/%x_%j.log
source /raid/$USER/projetos/overfitting_language_models/slurm/env.sh
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L                                   # isolamento: deve aparecer UMA GPU
nvidia-smi --query-gpu=memory.free --format=csv
$PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'disponível:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
$PY -m pytest -q
