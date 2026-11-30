#!/bin/bash
#SBATCH --job-name=mg-world
#SBATCH --partition=ovx01
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/raid/%u/projetos/overfitting_language_models/logs/%x_%j.log
source /raid/$USER/projetos/overfitting_language_models/slurm/env.sh
$PY -m memgen.world configs/world.yaml
