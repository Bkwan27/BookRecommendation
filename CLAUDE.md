# Project status: graph-ML book recommender (CS224W)

**Last updated: 2026-12-08.** Status report for the team and for Claude Code sessions in this repo.
`README.md` is the source of truth for the design, the invariants and how to run things; this file
tracks where the work stands. Update the date and the sections below whenever the state changes.

## Course requirements (read first)
The project follows the CS224W Fall 2026 project handout:
<https://docs.google.com/document/d/1DTp6Zek4YX3sIp-Sn6Xnoiexp0fNFYXZ/edit>. Check every change
against it.
- **Project type 1, "Real-world applications of GNNs":** book recommendation on goodbooks-10k (a
  public dataset), framed as a graph ML problem and solved with GNNs and PyG. The handout's
  recommender example: users and items as nodes, interactions as edges, Recall@K for ranking, RMSE
  for ratings, LightGCN as the reference model. Applying an existing model to a new dataset isn't
  enough. It asks for novelty or comprehensive analyses (ablations, comparisons between
  architectures).
- **Due Thursday 2026-12-10, 11:59pm PT:** a private draft link to the Medium blog post, the Medium
  account name, and the Google Colab. Don't publish the blog post; the staff review it first.
- **Grading (80% of the project grade):**
  - Blog post, 50 points: motivation and explanation of the data/task (10), appropriateness and
    explanation of the models (10), insights and results (10), figures (10), code snippets (10).
  - Colab, 25 points: code correctness and design (15); documentation, i.e. class/function
    descriptions and comments in the code (10).
  - Medium account name, 5 points.
- **The Colab must contain:**
  - a high-level summary of what the code does and what the task is;
  - all the code to reproduce the blog's results: data preprocessing, model definitions, training
    and evaluation;
  - detailed comments on what each cell does.
- **The blog post must:**
  - open with "By <names> as part of the Stanford CS224W course project.";
  - explain the graph ML step by step, for readers who know ML, deep learning and PyTorch but not
    graph ML;
  - include PyG code snippets with explanations;
  - have many figures (gifs > images > text), crediting any borrowed image;
  - cite papers as [1], [2], …;
  - link to the Colab that reproduces the results;
  - take about 10 minutes to read, and not criticise other research or research groups.
- **Compute:** the course gives GCP credits that can be linked to a Colab notebook (handout §4.5).
  That's a fallback while the cluster's GPU partition is failing.

**What this means for the work now:**
- **The Colab and the blog post are the graded deliverables.** The repository is how we get there.
  Until 12-10, work that can't reach the notebook or the blog doesn't count toward the grade.
- **Everything the blog reports must be reproducible from the Colab.**
- **Decided (2026-12-08): the blog's headline numbers come from the repository run.** Every result
  in this file comes from the repository's experts (`lightgcn/`, `pinsage/`, `graphtransformer/`),
  including the headline 0.0979.
  - The notebook's §13 reproduces it, from the released checkpoints or by retraining the experts
    with the reported runs' arguments.
  - The notebook's own PyG run is a second table if it finishes in time.
  - The professor confirmed that either a Colab or a repository counts as the code submission, so
    the repository is the fallback.
- **What we have for "comprehensive analyses":**
  - comparisons between architectures: three GNN experts, EASE and popularity;
  - ablations: plain average vs. tuned weights vs. per-user router, with and without EASE;
  - the oracle gap;
  - intent modes next to simple baselines;
  - RMSE next to the constant baselines;
  - GNNExplainer explanations.

## Summary
- **Two days to the deadline.** The PyG Colab notebook is complete on `bkwan/colab-pyg` and passes
  SMOKE on a GPU, but has never run on the full data. There is no blog draft in the repository. #4
  and #8 were merged into `main` on 2026-12-08.
- **Who does what (from 2026-12-08):** Sacha is the only one working on the code, with Claude Code;
  Bryan and Derek write the blog post. Sacha makes the open review fixes and approves and merges the
  PRs. Ask Bryan or Derek only for something urgent.
- **Headline (repository experts):** #8's MoE over the three experts + EASE + popularity is the val
  winner: test Recall@20 0.0979, against 0.0820 for the plain average of the three experts and
  0.0668 for the best single expert (LightGCN). See "Score-matrix router (#8)".
- **The plain average beats `moe.train_router`'s learned routers** (`runs/moe`, test 0.0820 against
  0.0791). Per-user routing only helps in #8, and only once EASE is an expert.
- **Intent modes (#9):** a tuned blend plus a bonus for books by an author or series the reader
  already knows (`balanced_bonus`) is the best 3-expert method on val and on test (test 0.0867). The
  "something new" mode's gain comes from its filter, not its weights. See "Intent modes (#9)".
- **All three experts have final checkpoints** on the shared split (fingerprint `54afd23cf75a`),
  each selected on `expert_select` val users only. On test they are within 0.003 Recall@20 of each
  other (0.064–0.067), well above popularity (0.040). EASE alone gets 0.0794, above all three.
- **Open PRs:** #9, #10, #11 and #12 (#4 and #8 are merged). See "Branches and PRs".

## Branches and PRs

| PR | Branch → base | Author | What | State (2026-12-08) |
|---|---|---|---|---|
| #4 | `derek/moe-shared` → `main` | Derek | Shared MoE code (val roles, shared loss and negatives, router, one-pass evaluation) and all the expert work (#5–#7) | Merged 2026-12-08 (`d1c973d`) |
| #8 | `bkwan/moe-score-router` → `main` | Bryan | Score-matrix router, EASE, rescore on the final checkpoints; contains #4 | Merged 2026-12-08. Its description still shows the old numbers |
| #9 | `derek/intent-modes` → `derek/moe-shared` | Derek | Intent modes (`moe/intents.py`, `runs/intents`) | Sacha re-reviewed 2026-12-08: docs-only fixes, then approve (see "Open review points") |
| #10 | `derek/colab-pyg` → `derek/intent-modes` | Derek | PyG Colab notebook (§1–§11), EASE expert (`moe/ease.py`, `runs/ease`), blog figures | Sacha re-reviewed 2026-12-08: re-run `runs/ease`, docs and figure fixes, then approve |
| #11 | `bkwan/colab-pyg` → `derek/colab-pyg` | Bryan | #10 and #8 merged (`9a25d5d`, 2026-12-08), plus notebook §9 (score router over the PyG experts) and §13 (reproduce 0.0979), RP3β | Open; Sacha checked the merge (see "PyG Colab notebook") |
| #12 | `bkwan/colab-pyg` → `main` | Bryan | The same branch as #11, against `main` | Duplicate of #11: close one |
| #5–#7 | into `derek/moe-shared` | Derek, Sacha | LightGCN and PinSAGE selection, final expert runs | Merged 2026-12-03 |

**Merge plan: merge #12, then close #9, #10 and #11 as merged through it.** #4 and #8 are in
`main`. Merging #9 on its own would now conflict with #8 in the README, while #12
(`bkwan/colab-pyg`, which contains #9 and #10) already has Bryan's resolution and merges cleanly.
Put the remaining review fixes on `bkwan/colab-pyg` first.
- **Stacked PRs** (#9, #10, #11) can only be merged through GitHub's asynchronous merge API:
  `gh api -X PUT repos/Bkwan27/BookRecommendation/pulls/<n>/merge-async -f merge_method=merge -f
  merge_action=direct_merge`, then poll `.../merge-async/<uuid>`. `gh pr merge` refuses them.

**After the merges:**
- Switch `BRANCH` in the notebook's setup cell back to `"main"`.
- Check the README's Colab link from `main`.
- Close whichever of #11 and #12 wasn't merged.

**Where to start new work:** notebook and blog work from `bkwan/colab-pyg`, which contains
everything, until the merges are done; then from `main`.

**Pull before pushing to a shared branch, and never force-push one.** A force-push from an old copy
silently drops the merges since.

## Rules that matter most
- **Course requirements first** (see the top section). With the deadline this close, finishing the
  Colab and the blog post comes before new experiments.
- **Selection:** experts pick checkpoints and configs on val Recall@20 of `expert_select` users
  only. The router fits on `router_fit` and tunes on `router_tune`. Nobody tunes on another role's
  users (README invariants 11–13).
- **Test is evaluated once**, on the selected checkpoint. **Never choose a run, config or epoch by
  test**, even when a val-worse run tests better (it has happened, see below). Report the val winner
  and say so. The same goes for recommendations in the README and the blog: argue them from val.
- **Every `results.json` records the fingerprint and `select_role`.** `moe/experts.py` refuses a
  run without both (or with `select_role` other than `expert_select`).
- **Use relative paths** (`--data data/processed`, `--out runs/<name>`), so `results.json` and logs
  don't record anyone's absolute local paths.
- **Commit** each run's `results.json` and `train.log`, both from the same command. Checkpoints
  (`*.pt`) and score matrices are gitignored; share checkpoints as GitHub release assets, not
  commits (see "Final expert checkpoints").
- **Run `python -m pytest -q tests` before pushing.** Test counts: 41 on `derek/moe-shared` and 46
  on `bkwan/colab-pyg`. One of them, the real-data split test, is skipped without `data/processed`.
- **Check the notebook with**
  `SMOKE=1 jupyter nbconvert --to notebook --execute notebooks/book_recommendation_pyg.ipynb`
  (about 30 s) after changing it, `common/` or `moe/`. Run it on a GPU as well as on a CPU: the §6
  device bug only showed on a GPU. PyG isn't installed in Sacha's Python, so use a separate
  environment with `torch_geometric==2.8.1`, `nbconvert` and `ipykernel`, created with
  `--system-site-packages` so it reuses the installed CUDA torch.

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
`runs/gt_d64_L2/results.json` got its `select_role` after the fact: its args show `max_users 0`,
i.e. it selected on 2,000 `expert_select` users. A `select_role_note` in the file says so.

**Checkpoint files** (gitignored, about 84 MB in total): `runs/lgcn_L3_d64/best.pt` (16 MB),
`runs/pinsage_sweep/lr3e-4/model.pt` (13 MB) and `runs/gt_d64_L2/best.pt` (55 MB). They are in the
public [`checkpoints-v1`](https://github.com/Bkwan27/BookRecommendation/releases/tag/checkpoints-v1)
release, renamed because two are called `best.pt`. Its notes give each file's SHA-256 and the
commands that move it back into place. The notebook's §13 downloads and verifies them. To fetch them
by hand, from the repo root:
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
  graph transformer on Hit@20. The graph transformer is the only repository expert with a rating
  head: RMSE 0.853 against 0.966 for always predicting the mean rating.
- **Val and test rank the experts differently.** On val, PinSAGE leads clearly and LightGCN is last;
  on test, LightGCN is best. Val-to-test drops: PinSAGE ~43%, graph transformer ~38%, LightGCN ~29%.
- **Which expert wins depends on the book, not the reader** (#9): the graph transformer is best on
  books by an author or series the reader already knows, and worst on new-author books.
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
The three final experts and default router settings, on the fixed code (`22bfee0`). The MoE kept
epoch 14 of 19, the counts-only router epoch 5 of 10. Val is all 10,552 `router_tune` users
(`runs/moe/val_router_tune.json`, evaluated afterwards for analysis; the routers picked their epoch
on 3,000 of them). Test is all 52,963 test users.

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
  Recall@20; both routers are about 18% above it.
- **Uniform is the val winner here**, on every val metric, and it also beats both routers on the
  `router_tune` users. So the router learns worse-than-uniform weights on the same kind of users it
  was tuned on; it isn't the val-to-test shift.
- **Weights** (mean gate on each user's top 20): the MoE gives the graph transformer 56–87% (most on
  unpopular books), PinSAGE 11–31% and LightGCN 2–14% (rising with book popularity). The
  counts-only router gives LightGCN 14–35%. Val and test weights match within 0.014 in every bucket.
- **The weights aren't stable from run to run.** Against the preliminary run (`runs/moe_prelim`),
  only `e5112d2`'s feature and cache changes differ, yet LightGCN's share went from about 1% to
  2–14% and the selected epoch from 9 to 14, while test Recall@20 moved by 0.0003. Any figure of
  these weights must say it's a single run (`figures/router_weights.png` does). The preliminary
  run's other rows match `runs/moe`; its MoE got test 0.0788. Its saved routers don't load with the
  current features.
- **The oracle is about twice the best expert.** That overstates what routing can gain (it is the
  best of three noisy per-user scores), but there is room above uniform.
- **Untested guess at the cause:** the router trains on 116 candidates per user (the user's val
  ratings, low stars included, plus 64 random and 32 hard negatives) with a star-graded loss. That
  probably favours the graph transformer, which was trained to order rated books by star, and
  penalises LightGCN on the hard negatives. Full-catalogue Recall@20 is a different task.

## Score-matrix router (#8, Bryan)
`moe/train_score_router.py` trains over precomputed `[users × books]` score matrices
(`moe/score_experts.py`, 2 GB each, written to `runs/moe_scores/`, gitignored), so router epochs are
cheap. It starts from grid-searched global weights (`--init grid`), uses BPR or listwise loss, and
can add a popularity expert and an EASE expert (`moe/score_ease.py`, tuned on `expert_select`). It
fits on `router_fit`. By default (`--grid-split half`), it searches the grid weights on a fixed half
of `router_tune` and picks epochs and the reported method on the other half. The README has a
section on it. Sacha approved it on 2026-12-06, after the cross-check below.
- **Safeguards:** `meta.json` records each expert run's fingerprint and `select_role`, and
  `train_score_router` refuses any expert not selected on `expert_select`.
- **The sweep** is `runs/moe_score_sweep.sh`: it rescores the three experts, then EASE, then trains
  the five router configs below (`slurm/expert.sbatch` on the cluster).
- **Not reportable:** #8's PR description still shows numbers from old expert runs that selected
  on all val users (0.0866 for grid weights, 0.0830 for uniform). They are superseded by the
  table below.

**Rescore on the final checkpoints** (2026-12-04, `runs/moe_scores/meta.json`, `runs/moe_score_*`).
Every config searches its grid on the same 5,276 `router_tune` users and selects on the other 5,276.
Test is all test users.

| Config | Uniform test R@20 | Selected method | Selection val R@20 | Test R@20 | Test N@20 |
|---|---|---|---|---|---|
| 3 experts, listwise (`3exp_list`) | 0.0820 | grid weights | 0.1421 | 0.0839 | 0.0630 |
| + EASE, BPR (`ease_bpr`) | 0.0824 | grid weights | 0.1508 | 0.0890 | 0.0654 |
| + EASE, listwise (`ease_list`) | 0.0824 | MoE | 0.1627 | 0.0969 | 0.0752 |
| + EASE, listwise, t=0.5 (`ease_list_t05`) | 0.0824 | grid weights | 0.1508 | 0.0890 | 0.0654 |
| **+ EASE + popularity, listwise (`ease_pop_list`)** | 0.0803 | **MoE** | **0.1641** | **0.0979** | 0.0749 |

"Uniform" averages every input of that config. With EASE and popularity in, it is 0.0803; the
3-expert plain average quoted elsewhere is 0.0820.
- **Cross-check passes:** the experts alone (0.0668, 0.0640, 0.0640) and the 3-expert uniform
  average (0.0820) match `runs/moe` exactly. EASE alone gets 0.0794 (selection val 0.1285).
- **The val winner is `ease_pop_list`'s MoE**, 19% above the 3-expert plain average and 47% above
  the best single expert on test. Its val lead over `ease_list` (0.0014 on 5,276 users) is within
  noise, so treat the two as tied.
- **The per-user router only helps with EASE and listwise loss.** With the three graph experts
  alone, and with BPR or t=0.5, no router epoch beats the grid weights, so the grid is selected.
- **Once EASE is in, the grid weights give LightGCN 0** (PinSAGE 0.5, graph transformer 0.4–0.45,
  EASE 0.05–0.1).
- **Read with `runs/moe`:** a tuned global weighting helps on its own (0.0839 against 0.0820), and
  per-user routing helps once EASE is an expert. `moe.train_router` has neither; #8 has both.
- **RP3β** (`moe/score_rp3beta.py`, `runs/moe_score_rp3_sweep.sh`, on `bkwan/colab-pyg`) hasn't run
  on the full data.

## Intent modes (#9, Derek, `runs/intents`)
`moe/intents.py` adds user-facing modes on top of the router. Each mode is a fixed weighting of the
three frozen experts: grid-searched on 4,000 `router_fit` users, checked on all `router_tune` users,
and test is evaluated once.
- **"Continuation" books** share an author or series with the reader's history. History means
  train books for val, and train + val books for test and serving.
- **Weights** are given as (LightGCN, PinSAGE, graph transformer).

| Mode | Weights | Val R@20 all | Test R@20 all | Test, continuation | Test, discovery |
|---|---|---|---|---|---|
| uniform | 1/3 each | 0.1351 | 0.0820 | 0.119 | 0.060 |
| balanced | (0, .5, .5) | 0.1435 | 0.0826 | 0.133 | 0.054 |
| **balanced_bonus** | (0, .5, .5) + β = 0.25 | **0.1520** | **0.0867** | **0.194** | 0.032 |
| familiar | (0, .25, .75) | 0.1285 | 0.0787 | 0.154 | 0.038 |
| continuation_first (rule) | none | 0.0681 | 0.0549 | 0.171 | 0 |
| discover (+ filter) | (.25, .5, .25) | 0.0821 | 0.0574 | 0 | 0.088 |
| uniform + filter | 1/3 each | 0.0809 | 0.0578 | 0 | **0.089** |

- **The graph transformer specialises in continuation books:** test 0.146 against 0.072–0.086 for
  the other two experts. On discovery books it gets 0.021 against 0.054–0.057.
- **`balanced_bonus` wins on val and on test**, overall and on continuation books. Its β was chosen
  on `router_fit`. It is a 3-expert method; its val users differ from #8's selection half, so don't
  compare the two pipelines' val numbers directly. The headline stays #8's.
- **`familiar`'s tuned weights lose to the no-learning rule on test** continuation books (0.154 vs.
  0.171), although they win on val (0.267 vs. 0.211). `balanced_bonus` beats both on val (0.346).
- **`discover` ≈ plain average + filter** (discovery recall: val 0.128 vs. 0.126, test 0.088 vs.
  0.089). The gain is the filter, not the weights.

## PyG Colab notebook (`notebooks/book_recommendation_pyg.ipynb`, on `bkwan/colab-pyg`)
The graded Colab. It clones the repository, installs `torch_geometric==2.8.1` and reuses `common/`
and `moe/`.

| § | Content | PyG |
|---|---|---|
| 1–2 | Setup, the shared data pipeline | |
| 3 | Graph of train ratings, with stars and recency on the edges | `HeteroData`, `T.ToUndirected` |
| 4 | One training loop and loss for every expert (`common.losses.shared_objective`); target edges hidden from message passing | |
| 5 | LightGCN | `torch_geometric.nn.models.LightGCN` |
| 6 | Heterogeneous GraphSAGE with book content (PinSAGE-style) | `SAGEConv`, `to_hetero` |
| 7 | Graph transformer with the star rating as an edge feature | `TransformerConv`, `HeteroConv` |
| 8 | EASE as a fourth expert; uniform; tuned blend; MoE router; oracle | via `moe/` |
| 9 | #8's score-matrix router over the PyG experts + EASE + RP3β + popularity | via `moe/` |
| 10 | Intent modes next to their baselines | via `moe/intents.py` |
| 11 | "Why this book?": GNNExplainer on LightGCN's own top pick | `torch_geometric.explain` |
| 12 | Summary table | |
| 13 | Optional: reproduce 0.0979 from `checkpoints-v1` (rescore + router) | |

- **Status:** the SMOKE run passes on CPU and on a GPU, but the notebook has **never run on the
  full data**. The cluster's GPU jobs failed with signal 53 (2026-12-05/06), and nobody has run it on
  Colab yet, so there are no PyG numbers.
- **Pre-run review fixes (Sacha, 2026-12-08):**
  - **§6 device bug:** GraphSAGE's lazy-initialization pass ran a CPU model on the GPU graph that §5
    left behind. The CPU-only SMOKE runs couldn't show it; on Colab it would have crashed after
    LightGCN.
  - **§14 saves the results:** it zips the run outputs (no score matrices) and downloads them, since
    a Colab VM's files are lost on disconnect.
  - **§13 can retrain the repository experts** (`RETRAIN_REPOSITORY_EXPERTS`) with the reported
    runs' arguments, so the notebook holds all the code behind the blog's headline. Its expected
    uniform is now 0.0803, the five-input average it prints. A second §13 cell regenerates
    `figures/`.
  - **RP3β is off by default** (`USE_RP3BETA = False`): §9 now runs the reported config, saving
    ~2 GB and a 96-configuration sweep that has never run on the full data.
  - **Smaller additions:**
    - a GPU guard on Colab;
    - peak GPU memory printed per section (`gpu_mem`);
    - a header comment on every code cell, and docstrings on the expert classes;
    - a constant-rating RMSE/accuracy row in §12;
    - "which numbers are which" in the overview, and 0.0803 vs. 0.0820 labelled in §8.
- **Local GPU:** the GTX 1660 Ti (6 GB) can't run the full notebook. §9 alone needs ~8.5 GB of
  score matrices on the GPU, and RAM is too tight to keep them on the CPU. Use a T4 or the GCP
  credits. The repository trainers do run locally.
- **Link for now:**
  <https://colab.research.google.com/github/Bkwan27/BookRecommendation/blob/bkwan/colab-pyg/notebooks/book_recommendation_pyg.ipynb>.
  The notebook sets `BRANCH = "bkwan/colab-pyg"`. Switch it to `"main"` after the merges; the
  README's link already points at `main`.
- **Memory on a T4 (15 GB), all estimates:**
  - Graph transformer: message passing over each reader's 30 most recent ratings (1.6M of 4.77M
    edges), plus DropEdge (keep 0.5) in training. About 5 GB for backward, down from about 29 GB
    on the full graph.
  - §9: by default four full score matrices on the GPU (popularity is a single row), about
    8.5 GB; 10.7 GB with `USE_RP3BETA = True`. On top of that, about 2 GB is still held from §5–8,
    plus about 1.2 GB for the grid search's standardized scores. The matrices stream from disk, so
    Colab's RAM isn't the limit.
  - §11: GNNExplainer over all 6.6M directed edges hasn't been measured.
- **Runtime:** estimated at 1–2 h, plus about 1 h for §13. Not measured.
- **Sacha checked Bryan's merge** (2026-12-08):
  - all of #10 and #8 are in, with no conflict markers;
  - Derek's code files are byte-identical;
  - every one of Derek's notebook cells survived, with the memory fix intact;
  - §13's SHA-256s match the release notes;
  - 45 tests pass, 1 skipped.

## Open review points (Sacha, 2026-12-08)
- **#9 (docs only):**
  - The README's "17–22% below each graph expert": it should be 14–18%.
  - Two README recommendations are argued from test; argue them from val (numbers in "Intent
    modes").
  - The PR description has the old test table and a claim that's no longer true.
- **#10:**
  - **`runs/ease`:** `train.log` and `results.json` come from different runs (the results file has
    hand-merged entries). Fix with one run of
    `python -m moe.ease --lams 30 100 300 1000 3000 10000 --variants pos all` (~8 min on CPU),
    committing both files.
  - "Best overall Recall@20" is claimed for the MoE router in the pipeline diagram before any PyG
    number exists.
  - "0.0803" in notebook §8 needs saying that it's the 5-input average.
  - The diagram's intent nodes predate #9's results.
  - `router_comparison.png`'s "best single expert" line should read "best single GNN expert" (EASE
    is above it).
  - `habit_vs_change.png`'s caption should say its two readers are picked extremes.
- These also apply to `bkwan/colab-pyg`. Sacha fixes them there, then merges #12 (see "Branches and
  PRs").
- **#8:** update the PR description, which still shows the old numbers and "pending" rows.

## Blog figures (`figures/`)
Built from committed runs by `figures/make_*.py`:
- `graph_overview` and `habit_vs_change` (`make_graph_figures.py`);
- `pipeline` (`make_pipeline_diagram.py`);
- `router_comparison`, `intent_modes` and `router_weights` (`make_results_charts.py`);
- `headline_results`, `score_router_configs`, `router_training`, `router_weights_ease`,
  `oracle_share` and `recall_by_activity` (`make_score_router_charts.py`, Bryan).

They show the repository-expert results. If the blog reports the notebook's PyG numbers instead,
they need regenerating from the notebook's outputs.

## Other small open items
- **PinSAGE `--epochs 0` crashes:** `fit()` calls `model.load_state_dict(None)` when no epoch ran
  (`pinsage/pinsage.py`, end of `fit`). Guard it or require `epochs >= 1`. (The notebook asserts
  `epochs >= 1`.)

## Next steps (deadline 2026-12-10, 11:59pm PT; in priority order)
1. **Run the Colab on a T4 with the full data (critical path, Sacha).**
   - Open the link above, choose Runtime → T4 GPU, then Run all.
   - If a cell fails, don't restart: fix it and continue from that cell, since the trained experts
     stay in memory.
   - Note each section's numbers, its `[gpu]` peak and its time.
   - Run §14 to download the results, and save the executed notebook (File → Download .ipynb).
     Commit both.
   - If time allows, run §13 (`REPRODUCE_REPORTED = True`), in a second session if one is
     available, to check it reproduces 0.0979.
2. **Which numbers the blog reports:** the repository run (the headline, ready now), with the
   notebook's PyG run as a second table if it finishes by Wed 2026-12-09, 8pm PT. §13 is the
   Colab's reproduction of the headline. If the Colab doesn't run end to end by then, the blog links
   the repository only.
3. **Close the reviews and merge (Sacha).** On `bkwan/colab-pyg`: the #9 doc fixes, and the #10
   EASE re-run and doc and figure fixes. Then merge #12, close #9, #10 and #11, switch `BRANCH` to
   `"main"`, and check the Colab link from `main`.
4. **Write the blog post (50 points).**
   - One person owns the Medium draft; the others can write in a shared Google Doc first (handout
     §4.3).
   - Cover each rubric item: motivation, data and task; the models and why they fit; insights and
     results; figures; PyG code snippets from the notebook.
   - In the results tables:
     - the plain average and the oracle gap in every table;
     - EASE next to the graph experts;
     - RMSE and star accuracy next to the constant baselines;
     - breakdowns by reader activity and book popularity (`recall_by_activity.png`).
   - Add the "By …" line, references and the Colab link.
   - Submit the private draft link and the Medium account name. Don't publish.
5. **Colab documentation pass (10 points):** every class and function has a docstring, every cell
   has a comment, and the top cell summarises the task and the results.
6. **Only if time allows:**
   - router seeds for the `ease_pop_list` / `ease_list` tie;
   - RP3β on the full data (§9 runs it);
   - the old optional items: the PinSAGE `--epochs 0` crash, a longer LightGCN run, PinSAGE
     defaults that reproduce the reported run.
   
   Dropped for the deadline: `moe.train_router` seeds and the shared-loss ablation. The notebook's
   experts all use the shared loss and all have rating heads.

## Environment notes
- **Versions this was verified with:** Python 3.12, torch 2.11.0+cu128, NumPy 2.1.1, SciPy 1.15.0,
  pandas 3.0.6, pytest 9.2.0, on Windows with a GTX 1660 Ti. PyG isn't installed on Sacha's
  machine, so the notebook was read there, not run. Derek's runs were on macOS (CPU; no sparse
  support on Apple MPS). The cluster path is `slurm/train_gpu.sbatch` (see the README), and
  `slurm/notebook.sbatch` runs the notebook and logs GPU memory.
- **Val split:** the committed `common/splits/val_roles_54afd23cf75a_seed0.npz` reproduces exactly
  on Windows with NumPy 2.1.1, on Derek's machine and on the Stanford cluster.
- **Background jobs on Windows:** if Claude Code stops a background shell (for example under RAM
  pressure), the Python training process it started can keep running and still write its log.
  Check for the process before restarting a run.
- **Router run cost:** a full `moe.train_router` run took about 41 min on the GTX 1660 Ti (8.5 min
  of it building the `router_fit` candidates) and peaked at about 5 GB of RAM.
- **Not committed:** the coarse once-per-epoch PinSAGE run (`runs/pinsage/`). The README quotes its
  numbers.
