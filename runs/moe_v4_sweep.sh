# v4 = v3 configs re-run on the published val roles (router_fit / router_tune; EASE tuned on expert_select).
# Scores in runs/moe/scores come from moe.score_experts on runs/moe_lightgcn, runs/moe_pinsage, runs/moe_gt.
set -e
sb() { sbatch --parsable -J $1 --time=01:00:00 "${@:2}"; }
EASE=$(sb v4_ease slurm/expert.sbatch -m moe.score_ease --out runs/moe/scores)
D="--dependency=afterok:$EASE slurm/expert.sbatch"
C='-m moe.train_score_router --scores runs/moe/scores --n-rand 100 --n-hard 10 --init grid'
E4='--experts lightgcn pinsage graph_transformer ease --grid-step 0.05'
E5='--experts lightgcn pinsage graph_transformer ease pop --grid-step 0.1'
sb v4_3exp_list     $D $C --grid-step 0.05 --loss listwise --lr 3e-4 --out runs/moe_v4_3exp_list
sb v4_ease_bpr      $D $C $E4 --lr 3e-4 --out runs/moe_v4_ease_bpr
sb v4_ease_list     $D $C $E4 --loss listwise --lr 3e-4 --out runs/moe_v4_ease_list
sb v4_ease_list_t05 $D $C $E4 --loss listwise --tau 0.5 --lr 3e-4 --out runs/moe_v4_ease_list_t05
sb v4_ease_pop_list $D $C $E5 --loss listwise --lr 3e-4 --out runs/moe_v4_ease_pop_list
