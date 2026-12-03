# Project status: graph-ML book recommender (CS224W)

**Last updated: 2026-12-03.** Status report for the team and for Claude Code sessions in this repo.
`README.md` is the source of truth for the design, the invariants and how to run things; this file
tracks where the work stands. Update the date and the sections below whenever the state changes.

## Summary
- **All three experts have final checkpoints** on the shared split (fingerprint `54afd23cf75a`), each
  selected on `expert_select` val users only. On test they are within 0.003 Recall@20 of each other
  (0.064–0.067), well above popularity (0.040).
- **The MoE router has not been run on real experts yet.** It is the next step. All three checkpoints
  load through `moe.experts.load_experts` and score correctly.
- **The PR stack is waiting on #4.** #4's review comments need fixes before the router is trained.

## Branches and PRs

| PR | Branch → base | Author | What | State |
|---|---|---|---|---|
| #4 | `derek/moe-shared` → `main` | Derek | Shared MoE code: published val roles, shared loss and negatives, router, one-pass evaluation | Open: two review rounds from Sacha, waiting on fixes |
| #5 | `derek/lightgcn-train` → `derek/moe-shared` | Derek | LightGCN selects on `expert_select`; first (CPU) run | Open |
| #6 | `sacha/pinsage-expert-select` → `derek/moe-shared` | Sacha | PinSAGE selects on `expert_select`; trained runs and a 6-run sweep | Open |
| none yet | `sacha/final-experts` | Sacha | #5 and #6 merged together, plus the final LightGCN and graph-transformer runs and this file | Pushed, no PR |

**Merge order:** #4 first. Then retarget #5 and #6 to `main` and merge them (they merge cleanly
with each other). Then `sacha/final-experts`, whose diff by then shrinks to the run results, the
README results rows and this file.

## Data and protocol
- **Data:** goodbooks-10k with the `common.process` defaults: 53,289 users and 9,996 books. Ratings
  are split per user in time order: 4,766,464 train, 599,154 val, 599,154 test. Fingerprint
  `54afd23cf75a`. Rebuild with `python -m common.process` (about 15 s); the output goes to
  `data/processed/`, which is gitignored.
- **Val-user roles** (`common/splits/val_roles_54afd23cf75a_seed0.npz`, loaded with
  `common.val_split.load_val_roles`):

  | Role | Users | Val targets | Used for |
  |---|---|---|---|
  | `expert_select` | 10,552 | 81,249 | each expert's checkpoint selection, only |
  | `router_fit` | 31,662 | 244,430 | training the router (experts frozen) |
  | `router_tune` | 10,552 | 80,881 | router epoch selection |

  The committed file reproduces exactly on Windows with NumPy 2.1.1 and on Derek's machine.

## Rules that matter most
- **Selection:** experts pick checkpoints and configs on val Recall@20 of `expert_select` users
  only. The router fits on `router_fit` and tunes on `router_tune`. Nobody tunes on another role's
  users (README invariants 11–13).
- **Test is evaluated once**, on the selected checkpoint. **Never choose a run, config or epoch by
  test**, even when a val-worse run tests better (it has happened, see below). Report the val winner
  and say so.
- **Every `results.json` records the fingerprint.** PinSAGE and LightGCN also record
  `select_role`; the graph transformer doesn't yet (see Open items).
- **Use relative paths** (`--data data/processed`, `--out runs/<name>`), so `results.json` and logs
  don't record anyone's absolute local paths.
- **Commit** each run's `results.json` and `train.log`. Checkpoints (`*.pt`) are gitignored; share
  them out of band.
- **Run `python -m pytest -q tests` before pushing** (34 tests on `sacha/final-experts`, about 11 s).

## Final expert checkpoints

| Expert | Run | Checkpoint picked | Selection val R@20 | Test R@20 | Test N@20 | Test Hit@20 | Test R@50 | Test RMSE |
|---|---|---|---|---|---|---|---|---|
| LightGCN L3 d64 | `runs/lgcn_L3_d64` | epoch 98 of 100 | 0.0940 | **0.0668** | **0.0490** | 0.313 | **0.134** | n/a |
| PinSAGE d128, lr 3e-4 | `runs/pinsage_sweep/lr3e-4` | after 4M pairs (~1.2 epochs) | 0.1116 | 0.0640 | **0.0490** | 0.299 | 0.122 | n/a |
| Graph transformer d64 L2 | `runs/gt_d64_L2` | epoch 21 of 25 | 0.1032* | 0.0640 | 0.0475 | **0.314** | 0.124 | **0.853** |
| Popularity / constant rating | `runs/popularity` | | | 0.0399 | 0.0313 | 0.187 | 0.073 | 0.966 |

\*The graph transformer checks a fixed sample of 2,000 `expert_select` users per epoch; the other
two check all 10,552. Test covers all 52,963 test users and all 599,154 held-out ratings. The graph
transformer's star accuracy is 0.490, against 0.379 for always predicting the majority star.

**Checkpoint files** (gitignored, about 84 MB in total):
`runs/lgcn_L3_d64/best.pt` (16 MB), `runs/pinsage_sweep/lr3e-4/model.pt` (13 MB) and
`runs/gt_d64_L2/best.pt` (55 MB).

**Reproduce** (each was trained on a GTX 1660 Ti, 6 GB):
```bash
python -m lightgcn.train --data_dir data/processed --layers 3 --dim 64 --name lgcn_L3_d64   # ~82 min
python -m pinsage.pinsage --data data/processed --out runs/pinsage_sweep/lr3e-4 --lr 3e-4 \
    --pairs-per-epoch 400000 --epochs 40 --patience 6                                     # ~1-2 min
python -m graphtransformer.train_graph_transformer --processed-dir data/processed \
    --device cuda --out runs/gt_d64_L2                                                   # ~25 min
```
Every expert uses at most about 1.1 GB of GPU memory, so all three can train side by side on a 6 GB
card.

## What the results say
- **The experts are nearly tied on average.** LightGCN is best on Recall@20 and Recall@50, and the
  graph transformer on Hit@20. The graph transformer is the only expert with a rating head: RMSE
  0.853 against 0.966 for always predicting the mean rating.
- **Val and test rank the experts differently.** On val, PinSAGE leads clearly and LightGCN is last;
  on test, LightGCN is best. Val-to-test drops: PinSAGE ~43%, graph transformer ~38%, LightGCN ~29%.
  The router learns on val users, so **expect it to over-trust PinSAGE and the graph transformer**.
  Compare its weights on val and test.
- **The MoE has to win per user.** With the averages this close, the oracle gap (best expert per
  user minus the best single expert) shows how much any router can gain. Look at it first.
- **PinSAGE** (details in its README section and in #6):
  - Val peaks early and then declines while the training loss keeps falling, so it needs a val check
    every 400k pairs. The default once-per-epoch check is too coarse.
  - The final run is the best of 6 configurations on the same users, which flatters its val number
    a little; test is unaffected.
  - A longer user query (`--recent 10`) is worse on val but best on test (0.0648). That fits an
    untested guess: test is further in time from a user's train books than val is.
- **LightGCN hadn't quite converged.** Its best check was epoch 98 of 100, so more epochs may gain
  a little.
- **The graph transformer plateaued** from about epoch 15; differences after that are within the
  noise of the 2,000-user sample.

## Open items on #4 (Derek)
Fix these before training the router:
1. **`moe/router.py:45`, rating loss.** When expert dropout hides the graph transformer, the star
   mixture becomes about log(1e-12) for every star, so those candidates add an NLL of about 27. Also,
   with only one rating-head expert, the rating term gives the router zero gradient.
2. **`moe/experts.py`, selection check.** Reject runs whose `results.json` doesn't say
   `select_role == "expert_select"`. LightGCN (#5) and PinSAGE (#6) record it. The graph-transformer
   trainer has to start writing it, otherwise `runs/gt_d64_L2` would be rejected.
3. **`common/val_split.py:66-68`, split loader.** It demands bit-for-bit reproduction, and its checks
   are bare `assert`s. This hasn't caused a failure yet, so it's lower priority than items 1–2.

Minor:
- `corated_neighbors` overwrites a float32 CSR passed to it. No current caller does that.
- The graph-transformer trainer loads the val roles even in `--max-users` debug runs, and those runs
  select on training users, which include router users.
- `--val-seed` isn't checked against the experts.
- A missing fingerprint passes the loader silently.
- `--test-users N` evaluates fewer than N users, and an empty evaluation crashes.
- The router's per-epoch tune scores are cached in float16, and the cache is keyed by batch offset
  rather than user id.
- In the router's features, books with an unknown year get the newest year value (21 books).

## Next steps
1. **#4:** Derek fixes items 1–3 above, then #4, #5 and #6 merge, then `sacha/final-experts`.
2. **Checkpoints:** agree on one shared location for the three files above.
3. **Router on real experts:**
   ```bash
   python -m moe.train_router --lightgcn runs/lgcn_L3_d64 --pinsage runs/pinsage_sweep/lr3e-4 \
       --graph-transformer runs/gt_d64_L2 --device cuda --out runs/moe
   ```
   Report each expert alone, the uniform average, the counts-only router, the MoE and the oracle
   (README "MoE pipeline", step 5).
4. **Shared-loss decision** (open question on #4). The recommendation is to keep LightGCN and
   PinSAGE on their own losses for the headline numbers, and add a shared-loss PinSAGE only as an
   ablation if time allows. Until a second expert has a rating head, the MoE's star prediction is
   just the graph transformer's.
5. **Analysis and report:**
   - metrics by user-activity and book-popularity buckets;
   - router weights against those buckets, on val and on test;
   - RMSE and accuracy next to the constant baselines.
6. **Optional:**
   - a longer LightGCN run;
   - make PinSAGE's defaults reproduce the reported run;
   - the minor #4 items.

## Environment notes
- **Versions this was verified with:** Python 3.12, torch 2.11.0+cu128, NumPy 2.1.1, SciPy 1.15.0,
  pandas 3.0.6, pytest 9.2.0, on Windows with a GTX 1660 Ti. Derek's runs were on macOS (CPU; no
  sparse support on Apple MPS). The cluster path is `slurm/train_gpu.sbatch` (see the README).
- **Background jobs on Windows:** if Claude Code stops a background shell (for example under RAM
  pressure), the Python training process it started can keep running and still write its log.
  Check for the process before restarting a run.
- **Not committed:** the coarse once-per-epoch PinSAGE run (`runs/pinsage/`). The README quotes its
  numbers.
