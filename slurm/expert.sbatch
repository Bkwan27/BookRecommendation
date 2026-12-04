#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=runs/slurm-%x-%j.out
# Generic GPU launcher. Submit from the repo root (like train_gpu.sbatch):
#   sbatch -J name --time=HH:MM:SS slurm/expert.sbatch <python -m args...>
# The interpreter defaults to .venv-gpu/bin/python; override with PY=/path/to/python.
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
PY=${PY:-.venv-gpu/bin/python}
export PYTHONUNBUFFERED=1
$PY "$@"
