# Project status: graph-ML book recommender (CS224W)

**Last updated: 2026-12-08.** Status report for the team and for Claude Code sessions in this repo.
`README.md` is the source of truth for the design, the invariants and how to run things; this file
tracks where the work stands. Update the date and the sections below whenever the state changes.

## Summary
- **All three experts have final checkpoints** on the shared split (fingerprint `54afd23cf75a`), each
  selected on `expert_select` val users only. On test they are within 0.003 Recall@20 of each other
  (0.064–0.067), well above popularity (0.040).
- **The router has run on the fixed code (`runs/moe`), and the plain average of the three experts
  beats both learned routers**, on val (`router_tune` users) and on test (Recall@20 0.0820 against
  0.0791 for the MoE and 0.0785 counts-only). All three are 18–23% above the best single expert
  (0.0668). See "Router runs".
- **Bryan's #8 (score-matrix router plus an EASE expert) has been rescored on the final
  checkpoints, and its MoE with EASE beats uniform on val.** The val winner across its five configs
  (MoE over the three experts + EASE + popularity) gets test Recall@20 0.0979, against 0.0820 for
  the 3-expert uniform average. Its expert-alone and uniform numbers match `runs/moe` exactly.
  Without EASE, the per-user router doesn't move off the grid weights (0.0839). See "Score-matrix
  router (#8)".
- **The PyG Colab notebook has everything** (`notebooks/book_recommendation_pyg.ipynb`, branch
  `bkwan/colab-pyg`, PR #11 into `derek/colab-pyg`): Derek's `derek/colab-pyg` (PyG experts, router, intent modes,
  GNNExplainer) merged with #8, plus a new §9 that runs #8's score-matrix router over the PyG experts
  with EASE, RP3β and popularity, and an optional §13 that downloads `checkpoints-v1` and reproduces
  the reported `ease_pop_list` run. SMOKE run passes; not yet run on the full data on Colab.
- **Three open PRs.** #4 holds the shared code and all the expert work (on 2026-12-03 Bryan merged #7
  into it, which also marked #5 and #6 as merged); Derek pushed the review fixes (`e5112d2`) and
  Sacha approved it. #8 is Bryan's, against `main`. #11 (Bryan, 2026-12-06) is the notebook branch, against `derek/colab-pyg`.

## Branches and PRs

| PR | Branch → base | Author | What | State |
|---|---|---|---|---|
| #4 | `derek/moe-shared` → `main` | Derek | Shared MoE code (published val roles, shared loss and negatives, router, one-pass evaluation), plus #5, #6 and #7 below | Open: fixes pushed (`e5112d2`); approved by Sacha, Bryan's review pending |
| #5 | `derek/lightgcn-train` → `derek/moe-shared` | Derek | LightGCN selects on `expert_select`; first (CPU) run | Merged into `derek/moe-shared` (via #7) |
| #6 | `sacha/pinsage-expert-select` → `derek/moe-shared` | Sacha | PinSAGE selects on `expert_select`; trained runs and a 6-run sweep | Merged into `derek/moe-shared` (via #7) |
| #7 | `sacha/final-experts` → `derek/moe-shared` | Sacha | #5 and #6 merged together, plus the final LightGCN and graph-transformer runs and this file | Merged 2026-12-03 by Bryan |
| (none yet) | `derek/colab-pyg` | Derek | PyG Colab notebook, intent modes (`moe/intents.py`), blog figures; based on `bkwan/moe-score-router` at `65d5aef` | Pushed, no PR |
| #11 | `bkwan/colab-pyg` → `derek/colab-pyg` | Bryan | `derek/colab-pyg` (up to `83bb621`, 2026-12-08: EASE in §8, intent baselines, GT memory fix) + #8 (incl. RP3β) merged; notebook §9 score-matrix router (over the 3 GNN experts) and §13 reproduction | Open (2026-12-06); not yet run on full data (cluster GPU jobs failed with signal 53 on 2026-12-05/06) |
| #8 | `bkwan/moe-score-router` → `main` | Bryan | Score-matrix router, EASE expert, cluster sweep; contains all of #4 | Open: review fixes, `.gitignore` fix and rescore results pushed (2026-12-04); waiting on Sacha's cross-check |

**What's left to merge:** #4, then #8, then #11 (which contains both). `main` hasn't changed since #3 (2026-11-11). Bryan merged
`derek/moe-shared` into #8 (`9a1c704`), so #8 contains all of #4, and merging #8 alone would also
mark #4 as merged. Merging #4 first keeps #8's diff to Bryan's own work. The two merge cleanly.
Start new work from `derek/moe-shared` until #4 merges, then from `main`.

**Pull before pushing to `derek/moe-shared`, and never force-push it.** A force-push from a copy
older than the #7 merge would silently drop #5, #6 and #7 from #4.

## Rules that matter most
- **Selection:** experts pick checkpoints and configs on val Recall@20 of `expert_select` users
  only. The router fits on `router_fit` and tunes on `router_tune`. Nobody tunes on another role's
  users (README invariants 11–13).
- **Test is evaluated once**, on the selected checkpoint. **Never choose a run, config or epoch by
  test**, even when a val-worse run tests better (it has happened, see below). Report the val winner
  and say so.
- **Every `results.json` records the fingerprint and `select_role`.** `moe/experts.py` refuses a
  run without both (or with `select_role` other than `expert_select`).
- **Use relative paths** (`--data data/processed`, `--out runs/<name>`), so `results.json` and logs
  don't record anyone's absolute local paths.
- **Commit** each run's `results.json` and `train.log`. Checkpoints (`*.pt`) are gitignored; share
  them as GitHub release assets, not commits (see "Final expert checkpoints").
- **Run `python -m pytest -q tests` before pushing** (41 tests on `derek/moe-shared`, 46 on `bkwan/colab-pyg`).
- **Check the notebook with** `SMOKE=1 jupyter nbconvert --to notebook --execute notebooks/book_recommendation_pyg.ipynb`
  (about 30 s on CPU) after changing `common/` or `moe/`.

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

**Checkpoint files** (gitignored, about 84 MB in total): `runs/lgcn_L3_d64/best.pt` (16 MB),
`runs/pinsage_sweep/lr3e-4/model.pt` (13 MB) and `runs/gt_d64_L2/best.pt` (55 MB). They are in the
public [`checkpoints-v1`](https://github.com/Bkwan27/BookRecommendation/releases/tag/checkpoints-v1)
release, renamed because two are called `best.pt`. Its notes give each file's SHA-256 and the
commands that move it back into place. To fetch them, from the repo root:
```bash
gh release download checkpoints-v1 -R Bkwan27/BookRecommendation -D ckpt
mv ckpt/lgcn_L3_d64-best.pt runs/lgcn_L3_d64/best.pt
mv ckpt/pinsage_lr3e-4-model.pt runs/pinsage_sweep/lr3e-4/model.pt
mv ckpt/gt_d64_L2-best.pt runs/gt_d64_L2/best.pt && rmdir ckpt
```

Every expert uses at most about 1.1 GB of GPU memory, so all three can train side by side on a 6 GB
card.

## What the results say
- **The experts are nearly tied on average.** LightGCN is best on Recall@20 and Recall@50, and the
  graph transformer on Hit@20. The graph transformer is the only expert with a rating head: RMSE
  0.853 against 0.966 for always predicting the mean rating.
- **Val and test rank the experts differently.** On val, PinSAGE leads clearly and LightGCN is last;
  on test, LightGCN is best. Val-to-test drops: PinSAGE ~43%, graph transformer ~38%, LightGCN ~29%.
  The MoE router does give LightGCN little weight (2–14%), but it also loses to the plain average
  on val, so the problem isn't only the val-to-test shift (see "Router runs").
- **The MoE has to win per user.** With the averages this close, the oracle gap (best expert per
  user minus the best single expert) shows how much any router can gain. It is large: 0.131 against
  0.067 on test.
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

## Router runs (`runs/moe`, Sacha, 2026-12-03)
The reported run: the three final experts and default router settings, on the fixed code
(`22bfee0`, after `e5112d2`). The MoE kept epoch 14 of 19, the counts-only router epoch 5 of 10.
Val is all 10,552 `router_tune` users (`runs/moe/val_router_tune.json`, evaluated afterwards for
analysis; the routers picked their epoch on 3,000 of them). Test is all 52,963 test users.

| Method | Val R@20 | Test R@20 | Test N@20 | Test Hit@20 | Test R@50 |
|---|---|---|---|---|---|
| LightGCN alone | 0.0941 | 0.0668 | 0.0490 | 0.313 | 0.134 |
| PinSAGE alone | 0.1115 | 0.0640 | 0.0490 | 0.299 | 0.122 |
| Graph transformer alone | 0.0950 | 0.0640 | 0.0475 | 0.314 | 0.124 |
| **Uniform average** | **0.1351** | **0.0820** | **0.0606** | 0.374 | **0.158** |
| MoE router | 0.1270 | 0.0791 | 0.0589 | **0.376** | 0.150 |
| Counts-only router | 0.1258 | 0.0785 | 0.0580 | 0.368 | 0.150 |
| Oracle (best expert per user) | 0.1898 | 0.1311 | | | |

- **Each expert alone reproduces its own run's test numbers exactly**, so the adapters and the
  one-pass evaluation agree with the expert trainers.
- **Combining experts is where the gain is.** The uniform average is 23% above LightGCN on test
  Recall@20; both routers are about 18% above it, so learning per-user weights gives back part of
  that.
- **The val winner is the uniform average**, on every val metric. It is the method to report unless
  something beats it on `router_tune` (see #8). The MoE's slightly higher test Hit@20 can't be used
  to pick it.
- **It isn't the val-to-test shift.** Uniform also beats both routers on the `router_tune` users,
  so the router learns worse-than-uniform weights on the same kind of users it was tuned on.
- **Weights** (mean gate on each user's top 20): the MoE gives the graph transformer 56–87% (most on
  unpopular books), PinSAGE 11–31% and LightGCN 2–14% (rising with book popularity). The
  counts-only router gives LightGCN 14–35%. Val and test weights match within 0.014 in every bucket.
- **The weights aren't stable from run to run.** Against the preliminary run below, only
  `e5112d2`'s feature and cache changes differ, yet LightGCN's share went from about 1% to 2–14% and
  the selected epoch from 9 to 14, while test Recall@20 moved by 0.0003. Run a few `--seed`s before
  the report reads anything into the weights.
- **The oracle is about twice the best expert.** That overstates what routing can gain (it is the
  best of three noisy per-user scores), but there is room above uniform.
- **Untested guess at the cause:** the router trains on 116 candidates per user (the user's val
  ratings, low stars included, plus 64 random and 32 hard negatives) with a star-graded loss. That
  probably favours the graph transformer, which was trained to order rated books by star, and
  penalises LightGCN on the hard negatives. Full-catalogue Recall@20 is a different task.
- **Preliminary run** (`runs/moe_prelim`, code at `9348fba`, before `e5112d2`): identical expert,
  uniform and oracle rows, and test Recall@20 0.0788 (MoE) and 0.0785 (counts-only). Its logged
  `rating` loss (3.6–3.7, against about 1.09 now) was inflated by the dropout bug, which never
  affected a ranking, because that term gives the router no gradient. Its saved routers don't load
  with the new features.

## Score-matrix router (#8, Bryan, 2026-12-03)
`moe/train_score_router.py` trains over precomputed `[users × books]` score matrices
(`moe/score_experts.py`, 2 GB each, written to `runs/moe_scores/`), so router epochs are cheap. It
starts from grid-searched global weights (`--init grid`), uses BPR or listwise loss, and can add a
popularity expert and an EASE expert (`moe/score_ease.py`, tuned on `expert_select`). It fits on
`router_fit`. By default (`--grid-split half`), it searches the grid weights on a fixed half of
`router_tune` and picks epochs and the reported method on the other half. The README has a section
on it. The sweep runs on the cluster: `runs/moe_score_sweep.sh` rescores the three final experts,
then EASE, then trains five router configs into `runs/moe_score_*` (`slurm/expert.sbatch`).
- **Review fixes** (`8b521e9`, `034a440`, 2026-12-03; checked by Sacha, 41 tests pass on #8):
  - `meta.json` records each expert run's fingerprint and `select_role`, and `train_score_router`
    refuses any expert not selected on `expert_select` (a test covers this).
  - The default paths (`runs/moe_scores`, `runs/moe_score`) no longer collide with `runs/moe`.
  - An end-to-end test on the synthetic data, a README section, the slurm Python path, no
    `--val-seed` flag, and `ValueError` instead of bare `assert`s.
  - The grid search and the selection use disjoint halves of `router_tune` (review item 6).
  - The non-compliant `runs/moe_{lightgcn,pinsage,gt}` are dropped.
- **`.gitignore`:** fixed (2026-12-04). `runs/moe_scores/*.npy` and `*.npz` are ignored, and
  `meta.json` is committed.
- **Rescore on the final checkpoints** (2026-12-04, `runs/moe_scores`, `runs/moe_score_*`).
  `meta.json` shows all three `checkpoints-v1` runs with `select_role: expert_select`. Every config
  searches its grid on the same 5,276 `router_tune` users and selects on the other 5,276. Test is
  all test users.

  | Config | Uniform test R@20 | Selected method | Selection val R@20 | Test R@20 | Test N@20 |
  |---|---|---|---|---|---|
  | 3 experts, listwise (`3exp_list`) | 0.0820 | grid weights | 0.1421 | 0.0839 | 0.0630 |
  | + EASE, BPR (`ease_bpr`) | 0.0824 | grid weights | 0.1508 | 0.0890 | 0.0654 |
  | + EASE, listwise (`ease_list`) | 0.0824 | MoE | 0.1627 | 0.0969 | 0.0752 |
  | + EASE, listwise, t=0.5 (`ease_list_t05`) | 0.0824 | grid weights | 0.1508 | 0.0890 | 0.0654 |
  | **+ EASE + popularity, listwise (`ease_pop_list`)** | 0.0803 | **MoE** | **0.1641** | **0.0979** | 0.0749 |

  - **Cross-check passes:** the experts alone (0.0668, 0.0640, 0.0640) and the 3-expert uniform
    average (0.0820) match `runs/moe` exactly. EASE alone gets 0.0794 (selection val 0.1285).
  - **The val winner is `ease_pop_list`'s MoE**, 19% above uniform and 47% above the best single
    expert on test. Its val lead over `ease_list` (0.0014 on 5,276 users) is within noise, so treat
    the two as tied.
  - **The per-user router only helps with EASE and listwise loss.** With the three graph experts
    alone, and with BPR or t=0.5, no router epoch beats the grid weights, so the grid is selected.
  - Once EASE is in, the grid weights give LightGCN 0 (PinSAGE 0.5, graph transformer 0.4–0.45,
    EASE 0.05–0.1).
- **Earlier results, not reportable** (test Recall@20, from the PR description, on the old expert
  runs that selected on all val users): the 3-expert sweep picked the grid-tuned fixed weighting,
  0.0866, against 0.0830 for uniform, and its per-user router stayed at the grid weights. EASE alone
  got 0.0794, above every graph expert.
- **Read with `runs/moe`:** a tuned global weighting helps on its own (0.0839 against 0.0820), and
  per-user routing helps once EASE is an expert. `moe.train_router` has neither; #8 has both.

## #4 review items: fixed (Derek, 2026-12-03)
All of Sacha's review comments on #4 are addressed, each with a regression test (41 tests).
1. **Rating loss (`moe/router.py`).** `mix_star_logprob` now also returns where the mixture is
   defined. Candidates whose rating-head experts were all hidden by expert dropout are left out of
   the rating term, instead of adding an NLL of ~27. With one rating-head expert the term still gives
   the router no gradient; that's documented in the README, not a bug.
2. **Selection check (`moe/experts.py`).** Runs are refused without a fingerprint, with another one,
   or unless `select_role == "expert_select"`. The graph-transformer trainer now writes
   `select_role`, and `--max-users` debug runs write `debug_max_users` (refused).
   `runs/gt_d64_L2/results.json` got the field after the fact (its args show `max_users 0`, i.e. it
   selected on 2,000 `expert_select` users); a `select_role_note` says so. All four committed
   expert runs pass the check.
3. **Split loader (`common/val_split.py`).** The committed file is authoritative: it's not
   regenerated on load, mismatches raise `ValueError`, and `write_published` refuses to replace a
   different file without `--force`. Reproducibility is a test (passes on the real data here).

Minor, also fixed:
- `corated_neighbors` copies a CSR input.
- The graph-transformer trainer loads the processed data once, and loads val roles only for
  non-debug runs.
- `--val-seed` was removed from `moe.train_router`; seed 0 is fixed.
- `--test-users N` samples from users with test targets; an empty evaluation raises.
- The tune cache is float32 and is checked by user ids.
- Unknown publication years get a neutral value plus a flag.
- The PinSAGE adapter leaves the model in eval mode.

## Other small open items
- **Absolute local paths in committed results:** fixed (`args.data_dir` is now `data/processed` in
  both files).
- **PinSAGE `--epochs 0` crashes:** `fit()` calls `model.load_state_dict(None)` when no epoch ran
  (`pinsage/pinsage.py`, end of `fit`). Guard it or require `epochs >= 1`.

## Next steps
1. **Merge #4** once Bryan has reviewed it; Sacha has approved.
2. **#8: approval, then merge after #4.** The review fixes, the `.gitignore` fix and the rescore
   are in (see "Score-matrix router (#8)"). What's left:
   - Update the PR description, which still shows the old numbers (Bryan).
   - **Cross-check (Sacha):** the expert-alone and uniform test numbers match `runs/moe` (see the
     section above). If Sacha agrees, Sacha approves #8.
3. **Choose the reported method on `router_tune` only**, among each expert alone, the uniform
   average, the grid-tuned weighting, and the MoE from either pipeline, with and without EASE. Never
   choose by test. So far, #8's MoE with EASE (+ popularity) is the val winner (selection val
   0.1641, test 0.0979). `runs/moe`'s MoE loses to uniform, and #8's per-user router without EASE
   stays at the grid weights; report both alongside it. A few router seeds would show whether the
   tie between `ease_pop_list` and `ease_list` holds.
4. **`moe.train_router` follow-ups**, only if the report uses its weights: run 2–3 `--seed`s,
   because the weights vary between runs, and save the `router_tune` evaluation and weights in its
   `results.json`, which today needs an ad hoc script. #8's grid initialisation already covers the
   "uniform as a floor" idea, so don't build it here. Each run takes about 40 min on Sacha's laptop
   and needs `--processed-dir data/processed`; the default is an absolute path that ends up in
   `results.json`.
5. **Shared-loss decision** (open question on #4). The recommendation is to keep LightGCN and
   PinSAGE on their own losses for the headline numbers, and add a shared-loss PinSAGE only as an
   ablation if time allows. Until a second expert has a rating head, the MoE's star prediction is
   just the graph transformer's, and the rating term doesn't train the router at all.
6. **Analysis and report:**
   - the uniform average as a baseline in every table, and the oracle gap;
   - EASE, a non-graph model that beats every graph expert alone in #8, next to the graph experts;
   - metrics by user-activity and book-popularity buckets;
   - router weights against those buckets, on val and on test;
   - RMSE and accuracy next to the constant baselines.
7. **Colab notebook:** run `bkwan/colab-pyg` on a Colab T4
   with the full data, and check §9's memory use (six 2 GB matrices on the GPU) and §13's reproduction
   of 0.0979. RP3β (`moe/score_rp3beta.py`, `runs/moe_score_rp3_sweep.sh`) hasn't run on the full data.
8. **Optional:**
   - PinSAGE `--epochs 0` crash (Sacha, see "Other small open items");
   - a longer LightGCN run;
   - make PinSAGE's defaults reproduce the reported run.

## Environment notes
- **Versions this was verified with:** Python 3.12, torch 2.11.0+cu128, NumPy 2.1.1, SciPy 1.15.0,
  pandas 3.0.6, pytest 9.2.0, on Windows with a GTX 1660 Ti. Derek's runs were on macOS (CPU; no
  sparse support on Apple MPS). The cluster path is `slurm/train_gpu.sbatch` (see the README).
- **Val split:** the committed `common/splits/val_roles_54afd23cf75a_seed0.npz` reproduces exactly
  on Windows with NumPy 2.1.1 and on Derek's machine.
- **Background jobs on Windows:** if Claude Code stops a background shell (for example under RAM
  pressure), the Python training process it started can keep running and still write its log.
  Check for the process before restarting a run.
- **Router run cost:** a full `moe.train_router` run took about 41 min on the GTX 1660 Ti (8.5 min
  of it building the `router_fit` candidates) and peaked at about 5 GB of RAM.
- **Not committed:** the coarse once-per-epoch PinSAGE run (`runs/pinsage/`). The README quotes its
  numbers.
