#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=runs/slurm-%x-%j.out
# Run the PyG Colab notebook end to end on the full data (not SMOKE). Submit from the repo root:
#   sbatch -J colab_nb slurm/notebook.sbatch
# Writes the executed notebook to runs/colab_nb/ and logs GPU memory every 30 s to
# runs/colab_nb/gpu_mem.csv (so peak use can be compared with a Colab T4's 15 GB).
cd "$SLURM_SUBMIT_DIR"
PY=${PY:-.venv-gpu/bin/python}
export PYTHONUNBUFFERED=1 SMOKE=0
mkdir -p runs/colab_nb
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 30 > runs/colab_nb/gpu_mem.csv &
MON=$!
$PY -m jupyter nbconvert --to notebook --execute notebooks/book_recommendation_pyg.ipynb \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 \
    --output-dir runs/colab_nb --output book_recommendation_pyg.executed.ipynb
STATUS=$?
kill $MON
echo "peak GPU memory (MiB): $(tail -n +2 runs/colab_nb/gpu_mem.csv | awk -F', ' '{gsub(/ MiB/,"",$2); if ($2>m) m=$2} END {print m}')"
exit $STATUS
