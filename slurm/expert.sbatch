#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=runs/slurm-%x-%j.out
# Generic GPU launcher: sbatch -J name --time=HH:MM:SS slurm/expert.sbatch <python -m args...>
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
PY=${PY:-BookRecommendation/.venv-gpu/bin/python}
export PYTHONUNBUFFERED=1
$PY "$@"
