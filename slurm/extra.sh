#!/bin/bash
#SBATCH --job-name=mg-extra
#SBATCH --partition=ovx01
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/raid/%u/projetos/overfitting_language_models/logs/%x_%j.log
source /raid/$USER/projetos/overfitting_language_models/slurm/env.sh
echo "GPUs do job: $CUDA_VISIBLE_DEVICES"; nvidia-smi -L
$PY slurm/extra.py B C D
