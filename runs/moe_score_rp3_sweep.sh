# RP3beta expert on top of the existing runs/moe_scores (final experts + EASE, see moe_score_sweep.sh).
# Chain: RP3beta (tuned on expert_select) -> router configs with it, mirroring the two best EASE configs.
# Run from the repo root. Set PY if the GPU venv isn't .venv-gpu/ (PY=path/to/python bash runs/moe_score_rp3_sweep.sh).
set -e
export PY=${PY:-.venv-gpu/bin/python}
sb() { sbatch --parsable -J $1 --time=01:00:00 "${@:2}"; }
S=runs/moe_scores
RP3=$(sb ms_rp3 slurm/expert.sbatch -m moe.score_rp3beta --processed-dir data/processed --out $S)
D="--dependency=afterok:$RP3 slurm/expert.sbatch"
C="-m moe.train_score_router --processed-dir data/processed --scores $S --n-rand 100 --n-hard 10 --init grid --loss listwise --lr 3e-4"
sb ms_rp3_list          $D $C --experts lightgcn pinsage graph_transformer rp3beta --grid-step 0.05 --out runs/moe_score_rp3_list
sb ms_ease_rp3_list     $D $C --experts lightgcn pinsage graph_transformer ease rp3beta --grid-step 0.1 --out runs/moe_score_ease_rp3_list
sb ms_ease_rp3_pop_list $D $C --experts lightgcn pinsage graph_transformer ease rp3beta pop --grid-step 0.1 --out runs/moe_score_ease_rp3_pop_list
