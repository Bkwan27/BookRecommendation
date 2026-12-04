# Score-matrix MoE sweep (moe.train_score_router) on the final expert checkpoints (checkpoints-v1 release).
# Chain: rescore the three experts -> EASE (tuned on expert_select) -> five router configs.
# Run from the repo root. Set PY if the GPU venv isn't .venv-gpu/ (PY=path/to/python bash runs/moe_score_sweep.sh).
set -e
export PY=${PY:-.venv-gpu/bin/python}
sb() { sbatch --parsable -J $1 --time=01:00:00 "${@:2}"; }
S=runs/moe_scores
SCORE=$(sb ms_score slurm/expert.sbatch -m moe.score_experts --lightgcn runs/lgcn_L3_d64 \
        --pinsage runs/pinsage_sweep/lr3e-4 --graph-transformer runs/gt_d64_L2 --processed-dir data/processed --out $S)
EASE=$(sb ms_ease --dependency=afterok:$SCORE slurm/expert.sbatch -m moe.score_ease --processed-dir data/processed --out $S)
D="--dependency=afterok:$EASE slurm/expert.sbatch"
C="-m moe.train_score_router --processed-dir data/processed --scores $S --n-rand 100 --n-hard 10 --init grid"
E4='--experts lightgcn pinsage graph_transformer ease --grid-step 0.05'
E5='--experts lightgcn pinsage graph_transformer ease pop --grid-step 0.1'
sb ms_3exp_list     $D $C --grid-step 0.05 --loss listwise --lr 3e-4 --out runs/moe_score_3exp_list
sb ms_ease_bpr      $D $C $E4 --lr 3e-4 --out runs/moe_score_ease_bpr
sb ms_ease_list     $D $C $E4 --loss listwise --lr 3e-4 --out runs/moe_score_ease_list
sb ms_ease_list_t05 $D $C $E4 --loss listwise --tau 0.5 --lr 3e-4 --out runs/moe_score_ease_list_t05
sb ms_ease_pop_list $D $C $E5 --loss listwise --lr 3e-4 --out runs/moe_score_ease_pop_list
