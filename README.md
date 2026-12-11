# Book recommendation with graph neural networks

By Sacha Gregoire, Bryan Kwan and Derek Shi, as part of the Stanford CS224W course project.

We frame book recommendation as link prediction on a graph. Readers and books are nodes, and each rating is an edge between a reader and a book, labelled with its star rating. Given a reader's past ratings, a model ranks the whole catalogue (about 10,000 books) by how likely the reader is to rate each one 4 or 5 stars next. The data is [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k): 53k readers, 10k books and 6M ratings, split in time for each reader (the oldest 80% of their ratings for training, the next 10% for validation, the newest 10% for test).

Four models, which we call experts, score every book for every reader:
- **LightGCN:** learns reader and book embeddings, then smooths each one over its neighbours in the reader–book graph.
- **PinSAGE:** GraphSAGE-style convolutions over book neighbourhoods found by random walks, with book content (tags, author, series, language, year) as input.
- **Graph transformer:** attention over the books a reader has rated, where each book carries the star rating the reader gave it. It also predicts star ratings.
- **EASE:** a linear item–item model with a closed-form solution. It is not a GNN.

A mixture-of-experts router combines their scores (plus a popularity score), with expert weights that depend on the reader and the book. Two add-ons: intent modes, where the reader asks for "more like my library" or "something new", and GNNExplainer explanations of why a book was recommended (in the notebook).

- [Colab notebook](https://colab.research.google.com/github/Bkwan27/BookRecommendation/blob/main/notebooks/book_recommendation_pyg.ipynb): rebuilds the pipeline in PyTorch Geometric. Its PyG experts are trained in the notebook, so its numbers differ from the table below, which uses the repository's experts; the notebook's §13 reproduces the table. The notebook is saved with the outputs of a full run on a Colab T4 (see "Notebook results" below).
- [Released checkpoints](https://github.com/Bkwan27/BookRecommendation/releases/tag/checkpoints-v1) of the three graph experts.

## Results

Test set: all 52,963 readers with at least one liked (4–5 star) book in their test period. Each model ranks the full catalogue, minus the books the reader has already rated. RMSE is on all 599,154 test ratings; only the graph transformer predicts stars.

| Method | Recall@20 | NDCG@20 | RMSE |
|---|---|---|---|
| Popularity (most-liked books in training) | 0.0399 | 0.0313 | – |
| Constant rating (mean training rating) | – | – | 0.9664 |
| LightGCN | 0.0668 | 0.0490 | – |
| PinSAGE | 0.0640 | 0.0490 | – |
| Graph transformer | 0.0640 | 0.0475 | 0.8526 |
| EASE (linear, not a GNN) | 0.0794 | 0.0576 | – |
| Plain average of the three graph experts | 0.0820 | 0.0606 | – |
| Tuned global weights over the three graph experts | 0.0839 | 0.0630 | – |
| **MoE router over the three graph experts, EASE and popularity (reported)** | **0.0979** | **0.0749** | – |
| Oracle: best graph expert for each reader (an upper bound, not a method) | 0.1311 | – | – |

Every checkpoint, weight and method was chosen on validation readers only, and the test set was evaluated once. The reported method is the validation winner: of the five router configurations we trained, it has the highest validation Recall@20, ahead of each expert alone, the plain average and the tuned weights on the same readers. Its lead over the same router without popularity is within noise (0.0014 on 5,276 readers), so the two are effectively tied. Most of the gain comes from combining models: the plain average of the three graph experts is 23% above the best one alone, and tuned global weights add a little. The learned router beat fixed weights on validation only with EASE as one of its experts and a listwise loss.

**Reproduced on Colab (2026-12-09).** The notebook's §13 re-ran every committed result from the released checkpoints on a Colab T4 (`runs/repro/comparison.json`). The experts, popularity, EASE, the plain averages and the tuned weights reproduce exactly, or to within 1e-5. The learned routers' training isn't deterministic on a GPU, so they don't reproduce exactly: the reported router got 0.0968 (NDCG@20 0.0735) instead of 0.0979. It was again the validation winner, and every configuration selected the same method as before.

### Notebook results (PyG experts)

The Colab notebook retrains the three graph experts in PyTorch Geometric and runs the same EASE, routers and evaluation. The numbers below are from one full run on a Colab T4 (2026-12-08), on the same split and test readers as above; the results are in `runs/pyg_*` and in the notebook's saved outputs. Every PyG expert has a star-rating head.

| Method | Recall@20 | NDCG@20 | RMSE |
|---|---|---|---|
| Popularity | 0.0399 | 0.0313 | – |
| Constant rating | – | – | 0.9664 |
| PyG LightGCN | 0.0584 | 0.0444 | 0.8903 |
| PyG GraphSAGE with book content (PinSAGE-style) | 0.0591 | 0.0438 | 0.8781 |
| PyG graph transformer | 0.0524 | 0.0394 | 0.8541 |
| EASE | 0.0794 | 0.0576 | – |
| Plain average of the three PyG experts and EASE | 0.0832 | 0.0602 | – |
| Tuned global weights (graph transformer 0.8, EASE 0.2) | 0.0835 | 0.0606 | – |
| **Score router over the PyG experts, EASE and popularity: validation winner (counts-only router)** | **0.0866** | **0.0638** | – |
| Oracle: best of those five for each reader | 0.1451 | – | – |

The PyG experts are weaker than the repository's, but the main conclusion holds: combining models gives most of the gain. The selected method is the counts-only router, whose lead over the tuned weights on validation is small (0.0021 on 5,276 readers). The full MoE router got worse on validation from its first epoch and kept its tuned starting weights. In an earlier run with undertrained experts it was the validation winner instead, so its per-user gain isn't stable over these experts.

## Reproduce

```bash
pip install -r requirements.txt
python -m common.process     # raw CSVs -> data/processed/ (about 15 s); prints the split fingerprint, 54afd23cf75a
python -m moe.reproduce      # re-runs every committed result from the released checkpoints
```

`moe.reproduce` downloads the three expert checkpoints (SHA-256 checked), re-runs each committed run into `runs/repro/` without overwriting the committed ones, and prints each result next to the committed one. From the checkpoints it took 1 h 56 min on a Colab T4. `--retrain-experts` retrains the three experts first (a few more hours), and `--steps` runs a subset. The Colab notebook runs end to end on a Colab T4 with the full data (an estimated two hours for §1–12, of which the experts' training took about 35 minutes), and its optional §13 calls `moe.reproduce`. The sections below give the details.

## Repository map

- `common/`: the shared data pipeline (cleaning, the per-reader time split, masks, book features), evaluation metrics, the shared loss and negative sampling, and the fixed split of validation readers into model-selection and router groups.
- `lightgcn/`: the LightGCN expert and the popularity baseline.
- `pinsage/`: the PinSAGE expert.
- `graphtransformer/`: the graph-transformer expert, with its star-rating head.
- `moe/`: expert adapters, EASE, the routers, intent modes, and `reproduce.py`.
- `notebooks/`: the Colab notebook, built on PyTorch Geometric.
- `figures/`: the blog figures and the scripts that draw them.
- `runs/`: one folder per committed run, with its `results.json` and log (checkpoints are in the release).
- `tests/`: the pytest suite, run on a small synthetic dataset pushed through the real pipeline.
- `slurm/`: batch scripts for running on a Slurm GPU cluster.
- `data/`: the raw goodbooks-10k CSVs (CC BY-SA 4.0); `common.process` writes `data/processed/` here (not committed).

## Who did what

- **Sacha Gregoire:**
  - the shared data pipeline (`common/process.py`);
  - the PinSAGE expert;
  - `moe/reproduce.py`, which extends the notebook's §13 to every committed result;
  - the notebook's final fixes and its full-data runs on Colab.
- **Bryan Kwan:**
  - the LightGCN expert and the popularity baseline;
  - the ranking metrics;
  - the score-matrix router with its EASE, RP3β and popularity experts (the reported method);
  - the notebook's §9 and its first reproduction of the headline;
  - the score-router figures and the Slurm scripts.
- **Derek Shi:**
  - the graph-transformer expert;
  - the shared loss, negative sampling and validation-reader split;
  - the first MoE router and its one-pass evaluation;
  - the intent modes, and EASE as a fourth expert of the first router;
  - the PyG Colab notebook;
  - the graph, pipeline and intent-mode figures.

---

## Developer documentation

The rest of this page is the developer documentation: the data pipeline, the rules every model follows, and how to run each part.

## Dataset: goodbooks-10k

Source: https://github.com/zygmuntz/goodbooks-10k (Zygmunt Zając), licensed [CC BY-SA 4.0](data/LICENSE).

| File | Contents |
|---|---|
| `data/ratings.csv` | `user_id,book_id,rating`: 5,976,479 ratings, 53,424 users, 10,000 books, **sorted by time** (no timestamps) |
| `data/to_read.csv` | `user_id,book_id`: ~1M "to read" marks (a snapshot from the end of the timeline) |
| `data/books.csv` | book metadata (title, authors, year, avg rating, goodreads ids, ...) |
| `data/book_tags.csv` | `goodreads_book_id,tag_id,count`: user shelves/genres |
| `data/tags.csv` | `tag_id,tag_name` |
| `data/samples/` | small snippets of each file |

- `ratings.csv` rows are interleaved across users in global time order, so the row number is used as the clock.
- Every user has ≥19 ratings (median 111, max 200); books have 8–22,806 ratings. Stars: 1★ 2.1%, 2★ 6.0%, 3★ 22.9%, 4★ 35.8%, 5★ 33.2%.
- `book_tags.csv` uses `goodreads_book_id`; join through `books.csv`. The raw Goodreads XML (`books_xml/`) is not included.

## Quick start

```bash
pip install -r requirements.txt
python -m common.process            # raw CSVs -> data/processed/ (~15s, deterministic, gitignored)
python -m pytest -q tests           # pipeline invariants + all three experts on synthetic data (58 tests, ~20 s)
python -m graphtransformer.train_graph_transformer --device cuda --out runs/gt_full
```

`python -m common.process` prints a **fingerprint** (currently `54afd23cf75a` with the default config). If your fingerprint differs, you're not on the shared split.

## Repository layout

Everyone uses the `common/` code; the second column says who wrote each part.

| Path | Written by | What |
|---|---|---|
| `common/process.py` | Sacha | the **only** place the data is cleaned, split, masked and featurised |
| `common/metrics.py` | Bryan (from his `lightgcn/metrics.py`) | full-ranking Recall/Precision/NDCG/Hit@K, rating metrics, baselines |
| `common/expert.py` | Derek | expert interface + per-user score standardisation for the router |
| `common/losses.py` | Derek | **the shared objective** (BPR + graded + rating) over per-user candidate lists |
| `common/negatives.py` | Derek | train-only negatives: `PairSet`, co-rating neighbours, random + hard sampling |
| `common/val_split.py`, `common/splits/` | Derek | **published val-user roles**: expert selection vs. router fit / tune |
| `lightgcn/` | Bryan | LightGCN expert (+ MostPop baseline, FarmShare `slurm/` script) |
| `pinsage/` | Sacha | PinSAGE expert |
| `graphtransformer/` | Derek | graph-transformer expert |
| `moe/` (`experts`, `candidates`, `features`, `router`, `evaluate`, `train_router`, `ease`, `intents`) | Derek | expert adapters, the first router with its training and evaluation, EASE as a fourth expert (adapted from Bryan's), intent modes |
| `moe/` (`score_experts`, `score_ease`, `score_rp3beta`, `train_score_router`) | Bryan | score-matrix router (the reported method) with its EASE, RP3β and popularity experts |
| `moe/reproduce.py` | Sacha | re-runs every committed result |
| `notebooks/` | Derek, Bryan, Sacha | the PyG Colab notebook (see its section below) |
| `figures/` | Derek, Bryan | blog figures and the scripts that draw them |
| `slurm/` | Bryan | Slurm batch scripts |
| `tests/` | everyone | pipeline invariants, expert, router and reproduction tests |
| `runs/` | everyone | `results.json` per run (each records the split `fingerprint`) |

## Shared data pipeline (`common/`)

`python -m common.process` (defaults: `--raw-dir data --out-dir data/processed --split user_temporal`):

1. **Cleans ratings.** It keeps users and books with ≥10 positive (≥4★) ratings (10-core), which removes 135 users and 4 books. It then renumbers ids to `0..n-1`; `users.csv` / `books.csv` map them back to the raw ids. Result: 53,289 users × 9,996 books × 5.96M ratings.
2. **Splits each user's ratings in time order, using all star values:** oldest 80% → train, next 10% → val, newest 10% → test. That gives 4.77M / 599k / 599k.
3. **Ground truth** (`val`, `test`): held-out ratings of ≥4★ whose user and book both have a train positive.
4. **Masks:** `seen_before_val` = everything rated in train (any stars); `seen_before_test` = everything rated in train **or val**.
5. **Book features:**
   - 1,213 content tags (reader-status, ownership, date and rating shelves removed; synonyms merged);
   - categorical codes: author, series, language, year bucket;
   - numeric: `log_editions`, `series_position`.

   Goodreads' popularity and rating counters are **off by default** because they leak the held-out period.

Every model loads it the same way:

```python
from common.process import load_processed, load_item_features
data  = load_processed()           # dict of CSRs / arrays, see the docstring
feats = load_item_features()       # PinSAGE + graph transformer

data["train"]         # CSR [U x I] positive train edges -> LightGCN / PinSAGE graph, BPR positives
data["train_all"]     # all train ratings with stars (user, item, rating, t) -> graph transformer
data["val"], data["test"]                       # ground-truth CSRs
data["seen_before_val"], data["seen_before_test"]  # masks
data["fingerprint"]   # write this into results.json
```

- **LightGCN:** build the normalised adjacency from `data["train"]` only. Users are nodes `0..U-1` and books `U..U+I-1`.
- **PinSAGE:** the bipartite graph comes from `data["train"]`. Book node features come from `feats` (`tags` CSR, `numeric`, and categorical codes fed to `nn.Embedding`). Random walks run on the train graph only.
- **Graph transformer:** `graphtransformer.data.load_dataset()` wraps `data["train_all"]` into per-user histories.
- **Evaluation (all experts):**
  ```python
  from common.metrics import ranking_metrics
  val  = ranking_metrics(score_fn, data["val"],  data["seen_before_val"])
  test = ranking_metrics(score_fn, data["test"], data["seen_before_test"])
  ```
  `score_fn(user_ids) -> [B, n_items]` scores every book.

## Invariants (what we agreed on; every expert and the MoE must follow these)

**Data**
1. **One split.** Everyone loads `common.process` output with the default config, and every `results.json` records `fingerprint`. Results with different fingerprints are not compared or combined.
2. **One id space.** Use the processed indices only. Never mix in raw `user_id − 1` / `book_id − 1`, or anything from another branch's own split code.
3. **Inputs are train-only.** Graph edges, message passing, random walks, co-rating neighbours, sampled negatives, popularity counts and user histories are all built from train rows. Val/test rows are never inputs, including at evaluation time: **the input history for both val and test evaluation is the train period only.**
4. **Leak-free features.** Use the `common.process` feature set as-is: no `average_rating`, rating counts, star histograms or rating/sentiment shelves. Turning `--use-popularity-features` on is a labelled ablation, never a headline number.
5. **No `to_read` as positives.** It's an end-of-timeline snapshot and leaks the future. It may only appear in a labelled ablation, or as a separate edge type with its own result.

**Objective**

6. **Positive = ≥4★** (the processed `positive_threshold`).
7. **Same loss for every expert:** `L = L_BPR + 0.5·L_graded + 0.5·L_rating`. The graph transformer and the notebook's PyG experts follow it; the repository's LightGCN and PinSAGE kept their own losses (see "Experts").
   - BPR: per-user mean. Negatives are random unrated books, PinSAGE-style hard negatives (co-rated neighbours ranked 10–100, one more per epoch up to 8), and the user's own 1–2★ books.
   - Graded: within-user pairs with a rating gap ≥ 2.
   - Rating: 5-class cross-entropy.
   - Experts without a native rating head (LightGCN, PinSAGE) add a small MLP on `[z_u, z_v, z_u⊙z_v]` that outputs 5 star logits.
   - A plain-BPR version is kept as a *baseline*, not as the MoE expert.
8. **Hide targets during training.** An expert must not see the edges it's being trained to predict. The graph transformer hides each step's targets from the context. For LightGCN/PinSAGE, either drop the batch's target edges from propagation, or state in results that full-graph propagation was used. This matters for interpreting results, and it's why the router is trained on val.

**Evaluation**

9. **Rank the full catalogue and mask with the shared masks.** Val masks books rated in train; **test masks books rated in train and val** (any stars). Ground truth is `data["val"]` / `data["test"]`. Metrics come from `common.metrics.ranking_metrics` only.
10. **Report** Recall/NDCG/Precision/Hit@{10, 20, 50} plus RMSE/accuracy on all held-out ratings, next to the MostPop and constant-rating baselines from `common.metrics`.
11. **Model selection uses val Recall@20 of the `expert_select` users** (invariant 13). Test is evaluated **once**, on the selected checkpoint. Seeds are recorded.
12. **Same users.** Headline numbers use all users with targets (`--test-users 0`). Per-epoch val may use a fixed random sample of users.
13. **Published val-user roles** (`common/splits/val_roles_54afd23cf75a_seed0.npz`, built by `python -m common.val_split`, loaded with `common.val_split.load_val_roles`). Val users are divided once, stratified by number of train ratings:
    - `expert_select` (20%, 10,552 users): experts pick checkpoints here only;
    - `router_fit` (60%, 31,662): the router trains on these users' val ratings;
    - `router_tune` (20%, 10,552): router epoch selection.

    Nobody tunes on another role's users. Test (all users) is untouched.

## MoE pipeline

This section describes the first router, `moe.train_router`. The reported method is the score-matrix router further down: it adds EASE and popularity as experts and starts from tuned global weights.

```
               common.process (one split, masks, features, fingerprint)
                                   │
        ┌──────────────────────────┼──────────────────────────┐
     LightGCN                   PinSAGE              Graph transformer
   (IDs + graph)       (content + sampled graph)   (rating-aware attention)
        └──────── same loss, trained on TRAIN, frozen ────────┘
                                   │ score_all(users) / rating_logits
                        per-user standardised scores
                                   │
              router g(u, v) = softmax(MLP(features)) over 3 experts
            trained on VAL router_fit users, tuned on router_tune
                                   │
                          report once on TEST
```

1. **Train each expert** on train with the shared loss (invariants 6–8). Select its checkpoint on val Recall@20 of the `expert_select` users and freeze it. Each implements `common.expert.Expert`: `score_all(users) -> [B, I]`, plus `rating_logits` if it has a rating head.
2. **Build the router's training data from val, not train.** Experts have fit the train edges (LightGCN propagates over all of them), so a router trained on train would learn to always trust the most overfit expert.
   - For each val user, take a fixed candidate set: val targets + ~100 negatives (random, hard, and the user's 1–2★ books).
   - Precompute every expert's score and star probabilities for it, so router epochs take seconds.
   - Use the published roles (invariant 13): fit on `router_fit` users, select the epoch on `router_tune` users.
3. **Standardise scores per user** (`common.expert.standardize_per_user`) before mixing. BPR scores only matter within a user, so raw scales differ between experts.
4. **Router** `g(u, v) = softmax(MLP(x))` over the experts. Its inputs are computed from train only:
   - log(user's train ratings), log(book's train positives);
   - user rating mean/std and genre (tag) entropy, book year bucket;
   - the standardised expert scores, their disagreement, and an "expert available" flag (LightGCN can't score a brand-new user).
   - Mixed score = `Σ g_i · z_i`; mixed stars = `Σ g_i · p_i(stars)`.
   - Trained with the same loss (invariant 7) plus a small load-balancing penalty (e.g. `0.01·3·Σ_i mean(g_i)²`) and expert dropout, so it doesn't collapse onto one expert.
5. **Evaluate on test once**, with the shared metrics and masks (input history = train only). Report:
   - each expert alone;
   - a uniform average of the standardised scores (the MoE must beat this);
   - a router that only sees rating counts;
   - the MoE;
   - an oracle "best expert per user" upper bound.
6. **Analysis:** metrics broken down by user and book rating-count buckets, and the router's weights plotted against those counts. The expected pattern is LightGCN on popular books, PinSAGE on rarely rated books and light users, and attention on heavy, varied readers.

The runs bore this out only partly. In the reported router's weights (`figures/router_weights_ease.png`), LightGCN's share does rise with book popularity (6% to 26%). But the graph transformer, not PinSAGE, takes most of the weight on rarely rated books (60%), and the lightest readers lean more on LightGCN (31%, against 17% for the heaviest). Which expert actually wins depends more on the book than on the reader (see "Intent-aware recommendations").

Optional, not tried: joint fine-tuning of experts + router at a low learning rate. Keep it only if it beats step 5 on the `router_tune` users.

### Running it (`moe/`, Derek)

```bash
python -m moe.train_router --lightgcn runs/lgcn_L3_d64 --pinsage runs/pinsage_sweep/lr3e-4 \
    --graph-transformer runs/gt_d64_L2 --device cuda --out runs/moe      # any subset of experts works
```

| Module | What |
|---|---|
| `moe/experts.py` | adapters: load each expert from its trainer's run dir (fingerprint checked) behind `score_all` / `rating_logits` |
| `moe/candidates.py` | router training data: `router_fit` users' val ratings + random/hard negatives (excluding train *and* val rated books), each expert's score standardised over the unmasked catalogue |
| `moe/features.py` | router inputs φ(u, v), train-only (`full`, or `counts` for the baseline) |
| `moe/router.py` | gating MLP, score mixing, star-distribution mixing, load balancing, expert dropout |
| `moe/evaluate.py` | one-pass full-catalogue evaluation of every method, oracle, per-activity-bucket Recall@20, router weights by book popularity / user activity |
| `moe/train_router.py` | end to end → `runs/moe/results.json`, `moe.pt`, `router_counts.pt` |

The experts' expensive scoring runs once per user batch. On CPU the graph transformer dominates, so run this on a GPU (`--device cuda`).

### Intent-aware recommendations (`moe/intents.py`, Derek)

An add-on to the router, not a replacement. `moe.train_router` answers "what's the best list overall?". `moe.intents` lets the user say what they want and routes to the experts that are good at it.

**Why:** which expert wins depends on the *book*, not the reader. On test (`expert:*` rows of `runs/intents/results.json`), the graph transformer puts 14.6% of liked **continuation** books (same author or series as the reader's history) in the top 20, against 7.2–8.6% for PinSAGE and LightGCN. On **discovery** books it gets 2.1%, against 5.4–5.7%. Per-reader traits (activity, popularity of what they read, genre spread) don't predict the winner. That is probably why our first router (`moe.train_router`), built mostly on reader statistics, loses to the plain average (untested). #8's score router, which adds EASE and starts from tuned weights, does beat it (test 0.0979 vs. 0.0820).

| Mode | User says | Selection objective (on `router_fit`) | Extra rule |
|---|---|---|---|
| `balanced` | no preference | Recall@20 on all liked held-out books | |
| `balanced_bonus` | no preference / "more like my library" | `balanced` weights + β for continuation books, β chosen for overall Recall@20 | |
| `balanced_split` | no preference | separate weights for continuation books and for the rest | |
| `familiar` | "more like my library" | Recall@20 on **continuation** books | |
| `discover` | "something new" | Recall@20 on **discovery** books | continuation books are filtered out |
| `uniform` | baseline | plain average | |
| `uniform_filtered` | baseline for `discover` | plain average | continuation books are filtered out |
| `continuation_first` | baseline for `familiar` | none (no learning): same author / series first by popularity, then the rest | |
| `expert:<name>` | reference | each expert alone | |

Each mode is a fixed weighting of the frozen experts. Weights come from a simplex grid (`--grid-step`, default 0.25), selected on `router_fit` users, checked on `router_tune` users, and test is evaluated once (invariants 11–13). "Continuation" uses the reader's history: train books for val, train + val books for test and serving.

Each mode is reported on its own target type, plus metrics that need no targets (so they aren't sparse):
- `cont_share`: share of continuation books in the top 20;
- `authors`: distinct authors in the top 20;
- `novelty`: mean popularity percentile, where 0 = most popular;
- `coverage`: share of the catalogue recommended to anyone.

**Results** (3 experts; every choice below is made on val, `router_tune` readers, and test is reported once):
- **`balanced_bonus`** (β = 0.25) is the val winner overall (val Recall@20 0.152 vs. 0.147 for `balanced_split` and 0.135 for the plain average) and on continuation books (val 0.346). On test it gets 0.0867 overall vs. 0.0820 for the plain average, and 0.194 on continuation books.
- **For "more like my library", use `balanced_bonus`:** on val it beats both `familiar`'s tuned weights and the no-learning `continuation_first` rule on continuation books (0.346 vs. 0.267 and 0.211). On test, `familiar` even falls below the rule (0.154 vs. 0.171).
- **`discover`'s gain is the filter, not the weights:** on discovery books, `uniform_filtered` (plain average + the same filter) is about 0.002 below `discover` on val (0.126 vs. 0.128) and 0.001 above it on test (0.089 vs. 0.088). We use the plain average + filter for "something new" because it is simpler and the val gap is that small, not because of the test numbers.
- The no-learning `continuation_first` rule gets 0.055 overall on test, 38% above popularity (0.040) and 14–18% below each graph expert alone (0.064–0.067).

`tradeoff_val.png` plots continuation recall against discovery recall as the weights slide from `familiar` to `discover`.

```bash
python -m moe.intents --lightgcn runs/lgcn_L3_d64 --pinsage runs/pinsage_sweep/lr3e-4 \
    --graph-transformer runs/gt_d64_L2 --device cuda --out runs/intents
```

Serving: `moe.intents.IntentRecommender(experts, data, feats, modes).recommend(users, "discover", k=10)` returns book ids; `-1` means fewer than k books are eligible.

### Score-matrix router (`moe/train_score_router.py`, Bryan)

A second router pipeline that works from **precomputed** expert scores. Every expert scores from train history only, so a single `[users × books]` matrix per expert serves val and test. Each router epoch is then a lookup, which makes sweeps cheap (a few minutes per config on one GPU) and makes it easy to add experts that aren't graph models.

```bash
python -m moe.score_experts --lightgcn runs/lgcn_L3_d64 --pinsage runs/pinsage_sweep/lr3e-4 \
    --graph-transformer runs/gt_d64_L2 --processed-dir data/processed --out runs/moe_scores
python -m moe.score_ease --processed-dir data/processed --out runs/moe_scores        # optional EASE expert
python -m moe.score_rp3beta --processed-dir data/processed --out runs/moe_scores     # optional RP3beta expert
python -m moe.train_score_router --processed-dir data/processed --scores runs/moe_scores \
    --experts lightgcn pinsage graph_transformer ease --init grid --loss listwise --out runs/moe_score_ease_list
bash runs/moe_score_sweep.sh     # the whole chain on Slurm (slurm/expert.sbatch)
```

| Module | What |
|---|---|
| `moe/score_experts.py` | writes `<scores>/<expert>.npy` (float32, 2 GB each on the full data; gitignored) through the `moe/experts.py` adapters, plus the graph transformer's star predictions. `meta.json` records each run's fingerprint and `select_role` |
| `moe/score_ease.py` | EASE (Steck 2019), a closed-form item–item model on train positives. Its λ and input variant are tuned on **`expert_select`** users |
| `moe/score_rp3beta.py` | RP3beta (Paudel et al. 2017), a 3-step user→book→user→book random walk on the train graph with popularity down-weighted by `pop^β`. Its α, β, top-k pruning and input variant are tuned on **`expert_select`** users |
| `moe/train_score_router.py` | routers and evaluation → `results.json`, `log.txt`, `routers.pt` |

**How it differs from `moe.train_router`:**
- **Selection checks.** It refuses score matrices from another split, or from an expert whose `meta.json` entry doesn't say `select_role == "expert_select"`.
- **Users.** It fits on `router_fit` users. Grid weights, epochs and the reported method (the best on val Recall@20) are all picked on `router_tune` users, split into halves as described below.
- **Methods.** Besides each expert alone, the uniform average and the oracle, it reports a **grid-searched global weighting** (`router:grid`), a learned global weighting, a counts-only router and the full MoE. With `--init grid`, every router starts from the grid weights and learns a residual. Epoch 0 is a selection candidate, so a router can't end up worse on `router_tune` than the mix it started from. By default (`--grid-split half`), the grid search uses one fixed half of `router_tune` and epochs and the reported method are picked on the other half, so the grid mix gets no in-sample advantage. `--grid-split shared` uses all of `router_tune` for both.
- **Loss.** BPR or listwise softmax over each user's candidates (val positives against random, hard and the user's 1–2★ books), plus a graded term, load balancing and expert dropout. It is **not** `common.losses.shared_objective` and has no rating term, because only the graph transformer has a star head.
- **Optional experts.** It can add `ease`, `rp3beta` and a `pop` (train popularity) expert.
- **Router weights.** It reports them averaged over test **target** pairs, while `moe.evaluate` averages over each user's top-20 recommendations, so the two aren't directly comparable.

## Experts

All three load `common.process.load_processed()`, rank the full catalogue with the shared masks and
record the split fingerprint. `tests/test_integration.py` trains each one briefly on synthetic
data and scores it with `common.metrics`, so a broken import or id mismatch fails CI-style.

| | LightGCN | PinSAGE | Graph transformer |
|---|---|---|---|
| Shared split / masks / fingerprint (inv. 1–3, 9) | yes | yes | yes |
| Leak-free features, no to_read positives (4–5) | n/a (IDs only) | yes | yes |
| Shared objective incl. rating head (6–7) | **no**: plain BPR, uniform negatives | **no**: item–item max-margin loss | yes (`common.losses`) |
| Model selection on val Recall@20 of `expert_select` users (11, 13); records `select_role` | yes | yes | yes |
| Router adapter (`moe/experts.py`) | yes (no rating head) | yes (no rating head) | yes (with rating head) |

**Enforced, not just agreed:** `moe/experts.py` refuses a run whose `results.json` lacks the split `fingerprint`, has a different one, or doesn't say `select_role == "expert_select"`. That covers selection on all val users, on the router's roles, and graph-transformer `--max-users` debug runs, which record `debug_max_users`.

The router already works with experts that lack a rating head: their star distributions are left out of the mixture. With the graph transformer as the only rating-head expert, its renormalised weight is 1 wherever it's available, so **the router's rating term gives it no gradient**. The MoE's star prediction is the graph transformer's until a second expert has a rating head. The repository's LightGCN and PinSAGE keep their own losses (the **no** rows): moving them to `common.losses.shared_objective` was dropped for the deadline. The notebook's PyG versions of all three experts use the shared objective and all have rating heads.


### Graph transformer (`graphtransformer/`, Derek)

Candidate-aware attention over each user's ego-graph.
- **Tokens:** user u is a `[USER]` token plus one token per train-rated book. Each token is `book embedding + star (edge-type) embedding + recency embedding`.
- **Book embeddings:** an ID embedding (randomly dropped in training to simulate rarely rated books) plus the shared content features (tags, author, series, language, year, numeric), with one round of smoothing over the book–book co-rating graph (train edges only).
- **Scoring:** a transformer encoder runs over the ego-graph. Each candidate book cross-attends over the encoded library, and an MLP outputs a ranking score (BPR) and P(1..5 stars).
- **New users:** a user is defined by their library, so they need no retraining.

| Module | What |
|---|---|
| `data.py` | wraps `load_processed()` into per-user histories (all stars), targets, masks |
| `features.py` | wraps `load_item_features()` |
| `sampling.py` | per-step context/target masking, random + hard negatives, curriculum |
| `models/graph_transformer.py` | the model (~1.0M params at dim 64, 2 layers) |
| `losses.py` | the shared objective (invariant 7) |
| `evaluate.py` | shared-protocol evaluation (invariants 3, 9) |
| `train_graph_transformer.py` | training script |

```bash
python -m graphtransformer.train_graph_transformer --device cuda --out runs/gt_d64_L2
python -m graphtransformer.train_graph_transformer --dim 128 --layers 2 --out runs/gt_d128_L2
python -m graphtransformer.train_graph_transformer --max-users 4000 --epochs 2 --eval-users 500 --test-users 500   # smoke test
```
- **Epoch size:** an epoch visits each user once and hides ~20% of their train ratings, so ~956k targets per epoch. 25 epochs is the default.
- **GPU use:** batch sampling runs on the CPU. If the GPU is underused, raise `--batch-size` and the learning rate.
- **Output:** `runs/<name>/results.json` holds the args, fingerprint, per-epoch val history, test metrics and baselines.

| Model (fingerprint `54afd23cf75a`) | val R@20 | test R@20 | test N@20 | test Hit@20 | test RMSE | test star acc. |
|---|---|---|---|---|---|---|
| Graph transformer d64 L2, default config (`runs/gt_d64_L2`) | 0.1032* | 0.0640 | 0.0475 | 0.314 | 0.853 | 0.490 |
| Constant baselines (train mean / majority star) | | | | | 0.966 | 0.379 |

\*Best epoch 21 of 25, on the trainer's fixed sample of 2,000 `expert_select` users (`--eval-users`
default), so epochs 15–25 are within noise; test covers all 52,963 users and all 599,154 held-out
ratings. Trained in about 25 minutes on a GTX 1660 Ti (6 GB), about 1 GB of GPU memory.

### LightGCN (`lightgcn/`, Bryan)

Implicit-feedback LightGCN (He et al., 2020): ratings ≥ 4 are positive interactions. It is trained
with BPR and uniform negative sampling, and evaluated by full ranking over all books with
Recall/Precision/NDCG/HitRate@{10, 20, 50}. Val masks every book rated in train, and test masks
every book rated in train or val (any stars). It early-stops on val Recall@20, and the best
checkpoint is scored on test.

```bash
python -m common.process                       # shared split (once)
python -m lightgcn.data                        # print split stats
python -m lightgcn.train --popularity          # most-popular baseline
python -m lightgcn.train --layers 0            # MF-BPR baseline (no propagation)
python -m lightgcn.train --layers 3 --dim 64   # LightGCN
# GPU (FarmShare `gpu` partition, L40S); needs a CUDA torch venv in .venv-gpu (cu126 wheel)
sbatch slurm/train_gpu.sbatch --layers 3 --dim 64
```
CPU training is too slow to be practical (more than 15 minutes per epoch), so use the GPU script.

| Model (fingerprint `54afd23cf75a`) | val R@20 | val N@20 | test R@20 | test N@20 | test Hit@20 |
|---|---|---|---|---|---|
| Popularity | 0.0483 | 0.0383 | 0.0399 | 0.0313 | 0.187 |
| LightGCN L3 d64, CPU run (`runs/lgcn_L3_d64_bs65k_lr5e-3`) | 0.0931 | 0.0686 | 0.0664 | 0.0486 | 0.313 |
| **LightGCN L3 d64, default config on GPU (`runs/lgcn_L3_d64`)** | 0.0934 | 0.0689 | 0.0668 | 0.0490 | 0.313 |

The GPU run is the default config (batch 8192, lr 1e-3, 100 epochs) on a GTX 1660 Ti, about 50 s per
epoch, 82 minutes in total. It is selected on `expert_select` users (val R@20 0.0940) at epoch 98 of
100, so it had not quite converged either; more epochs may gain a little.

The CPU run used `--batch_size 65536 --lr 5e-3 --epochs 60`, selected on `expert_select` users (val R@20 0.0929; best epoch 60, so it was still improving slightly at the cap). Every step propagates the full graph (~3.7 s on a laptop CPU), so the large batch cuts an epoch from ~25 to ~3 minutes; torch has no sparse support on Apple MPS. The reported numbers are the GPU run's. Its checkpoint (`best.pt`, 16 MB) is gitignored and is in the [`checkpoints-v1`](https://github.com/Bkwan27/BookRecommendation/releases/tag/checkpoints-v1) release.

### PinSAGE (`pinsage/`, Sacha)

Following PinSAGE (Ying et al., 2018):
1. **Neighbourhoods:** random walks (book → reader → book, with restarts) on the *train* positive
   graph. Each book's most-visited books become its neighbours, weighted by visit count.
2. **Book input:** numeric features, author/series/language/era embeddings, a weighted tag bag and a
   book ID embedding.
3. **Convolutions:** two PinSAGE layers (importance pooling, concat, dense + ReLU, L2 norm) with a
   skip connection.
4. **Loss:** max-margin between two books a user liked close together in time and random books
   shared across the batch.
5. **Scoring:** user query = normalised mean of the user's latest train positives; score =
   cosine + book bias.
6. **Selection:** the best epoch on val Recall@20 of the `expert_select` users (`--select-role`,
   default `expert_select`; `all` = every val user, which overlaps the router's users; the router's
   own roles are rejected).
   `results.json` reports `val_select` (those users), `val` (all val users) and `test` (all test users).

```bash
python -m pinsage.pinsage                      # writes runs/pinsage/results.json
python -m pinsage.pinsage --dim 64 --epochs 10
# the reported run: lr 3e-4, val checked every 400k pairs (~1/8 of an epoch) instead of every epoch
python -m pinsage.pinsage --out runs/pinsage_sweep/lr3e-4 --lr 3e-4 --pairs-per-epoch 400000 --epochs 40 --patience 6
```

| Model (fingerprint `54afd23cf75a`) | val R@20 | val N@20 | test R@20 | test N@20 | test Hit@20 |
|---|---|---|---|---|---|
| PinSAGE d128, lr 3e-4 (`runs/pinsage_sweep/lr3e-4`) | 0.1117 | 0.0888 | 0.0640 | 0.0490 | 0.299 |

Selected on `expert_select` users (val R@20 0.1116) after 4M pairs, about 1.2 epochs; each run's
`train.log` has its curve. It is the best of a small sweep, every run checking val every 400k pairs
and selected on `expert_select` val R@20 only (about a minute each on a GTX 1660 Ti):

| Run (`runs/pinsage_ppe400k`, `runs/pinsage_sweep/*`) | `expert_select` val R@20 | test R@20 |
|---|---|---|
| **lr 3e-4** (reported) | **0.1116** | 0.0640 |
| default (lr 1e-3) | 0.1096 | 0.0644 |
| dropout 0.4 | 0.1092 | 0.0629 |
| dim 64 | 0.1086 | 0.0638 |
| user query = latest 10 train books (`--recent 10`) | 0.1002 | 0.0648 |
| user query = all train books (`--recent 0`) | 0.0743 | 0.0555 |

- **Check interval:** val R@20 peaks early and then declines while the training loss keeps falling.
  Checking only once per full epoch (the default) is too coarse: that run's first check (val R@20
  0.1057) was already its best.
- **Val and test disagree slightly:** several runs with lower val R@20 have higher test R@20. All test
  numbers except `--recent 0` are within 0.002. Checkpoints and configs are chosen on val only
  (invariant 11), so the reported row is the val winner. Being the best of six on the same users also
  flatters its val number a little; test is unaffected.
- **Possible temporal effect (untested):** a longer user query (`--recent 10`) is worse on val but
  best on test, consistent with test being further in time from the user's train books than val is.

The checkpoint (`model.pt`, 13 MB) is gitignored and is in the [`checkpoints-v1`](https://github.com/Bkwan27/BookRecommendation/releases/tag/checkpoints-v1) release.

## The PyG Colab notebook (`notebooks/book_recommendation_pyg.ipynb`)

Written by Derek. Bryan added the score-matrix router (§9) and the first reproduction of the headline
(§13). Sacha extended §13 to every committed result, made the pre-run fixes and ran it on Colab.

The submission notebook: the whole pipeline rebuilt on **PyTorch Geometric**, with a comment on every step. Open it in Colab with a GPU runtime and run all cells: [open in Colab](https://colab.research.google.com/github/Bkwan27/BookRecommendation/blob/main/notebooks/book_recommendation_pyg.ipynb). It clones `main`, installs `torch_geometric==2.8.1` (the tested version) and uses the shared `common/` and `moe/` code.

| § | What | PyG |
|---|---|---|
| 3 | user–book graph of train ratings, book content features, star ratings on edges | `HeteroData`, `T.ToUndirected` |
| 5 | LightGCN expert | `torch_geometric.nn.models.LightGCN` |
| 6 | heterogeneous GraphSAGE with book content (PinSAGE-style) | `SAGEConv`, `to_hetero` |
| 7 | graph transformer, attention with the star rating as an edge feature | `TransformerConv`, `HeteroConv` |
| 8 | EASE as a fourth expert, uniform average, tuned blend, MoE router; pointer to #8's reported method | via `moe/` |
| 9 | score-matrix router (#8's reported method) over the PyG experts + EASE + popularity, optionally RP3β | via `moe/train_score_router.py`, `moe/score_ease.py`, `moe/score_rp3beta.py`; checks that EASE/RP3β's train matrix equals the `HeteroData` edges |
| 10 | intent modes (balanced / familiar / discover) next to their baselines (uniform + filter, continuation first, tuned blend + bonus) | via `moe/intents.py` |
| 11 | "why this book?": LightGCN's own top pick explained on the full graph | `torch_geometric.explain`, `GNNExplainer` |
| 12 | summary table of every method's test metrics, with the popularity and constant-rating baselines | |
| 13 | optional (`REPRODUCE = True`): reproduce **every** committed result of the repository's experts (the blog post's numbers) with `moe/reproduce.py`, from the `checkpoints-v1` release (SHA-256 checked) or retrained with the reported runs' arguments (`RETRAIN_REPOSITORY_EXPERTS = True`), and print each next to the committed numbers. A second optional cell regenerates the blog figures. | via `moe/reproduce.py` |
| 14 | zip the run outputs (not the 2 GB score matrices) and download them before the Colab session ends | |

- **One training loop:** all three PyG experts share it. Each step samples users and some of their train ratings as targets, removes those target edges from message passing, and applies `common.losses.shared_objective`. Every expert has a rating head, so the router's star mixing is trainable.
- **Selection:** checkpoints are chosen on `expert_select` users, and each run writes `runs/pyg_<expert>/results.json` with the fingerprint and `select_role`.
- **Score-matrix router (§9):** the PyG experts' score matrices go to `runs/pyg_scores/` (2 GB each, gitignored) and the router to `runs/pyg_score_router/`. It holds every expert's matrix on the GPU (popularity is a single row): about 8 GiB for the default five-expert config (the reported one), plus about 3 GiB of working memory for the router's test passes and about 1 GiB still held from §5–8: about 12 GiB of a T4's ~14.7 GiB (the full run peaked at 12.6 GiB). `USE_RP3BETA = True` adds 2 GiB, which probably doesn't fit on a T4 (RP3β hasn't run on the full data). Its expert-alone test numbers are printed next to §5–7's as a cross-check.
- **Smoke run:** `SMOKE=1` runs the notebook on tiny synthetic data in about a minute, with all outputs in a temporary directory instead of `runs/` (`SMOKE=1 jupyter nbconvert --to notebook --execute notebooks/book_recommendation_pyg.ipynb`).
- **Overrides:** `NB_OVERRIDES='{"epochs": 1, "max_steps_per_epoch": 10}'` shortens training for a real-data check (a global `epochs` also replaces the per-expert `expert_epochs`).
- **GPU check:** on Colab the setup cell stops if the runtime has no GPU, and each training section prints its peak GPU memory (`gpu_mem`). Run SMOKE on a GPU as well as on a CPU: some device bugs only show on a GPU.
- **Graph transformer memory:** full-graph attention over all 4.77M train ratings needs ~29 GB, more than a T4. The notebook passes messages over each reader's 30 most recent ratings and keeps half of those edges per training step (DropEdge). `LinkNeighborLoader` would need the compiled `pyg-lib` / `torch-sparse` extensions.
- **Full run (Colab T4, 2026-12-08):** every cell ran in order, and the notebook is committed with its outputs. The experts' results are in `runs/pyg_lightgcn`, `runs/pyg_graphsage` and `runs/pyg_graph_transformer`, and the score router's in `runs/pyg_score_router` and `runs/pyg_scores/meta.json`. The three experts trained in about 35 minutes. GPU peaks: 2.5–4.9 GiB per expert, 4.7 GiB in §8, 12.6 GiB in §9, 10.8 GiB in §11. §9's score matrices reproduce §5–7's test numbers exactly, and its EASE and popularity match `runs/ease` and `runs/popularity`. The PyG experts' checkpoints (`model.pt`) are gitignored and not released.
- **Caveats:**
  - The PyG graph transformer is a two-tower model, unlike `graphtransformer/`, whose candidate book attends over the reader's library. In the full run it isn't the continuation specialist that the repository's graph transformer is (test recall on continuation books 0.068, against 0.146).
  - The PyG experts are trained in the notebook, so their numbers differ from the `checkpoints-v1` experts (see "Notebook results" at the top).
  - §11's GNNExplainer mask barely separates the reader's books in the full run (top three 1.77–1.78 of a possible 2, median 1.75), so its "because you read…" list is weak evidence.

## Running on Colab / a GPU cluster

```bash
git clone https://github.com/Bkwan27/BookRecommendation.git && cd BookRecommendation
pip install -r requirements.txt
python -m common.process                  # check the printed fingerprint
python -m graphtransformer.train_graph_transformer --device cuda --out runs/gt_full
```
`--device auto` picks CUDA, then MPS, then CPU. The co-rating neighbour cache is written to `data/processed/cache/`.

## Reproducing every reported result (`moe/reproduce.py`, Sacha)

Every committed run can be re-run with the arguments it recorded. Each step writes to `runs/repro/<run>/`
(the committed runs are never overwritten) and prints its key numbers next to the committed ones; the
table also goes to `runs/repro/comparison.json`.

```bash
python -m moe.reproduce                                    # every step, experts from the checkpoints-v1 release
python -m moe.reproduce --retrain-experts                  # retrain the three experts first
python -m moe.reproduce --steps popularity ease score_matrices score_ease_pop_list   # a subset, in this order
```

| Step | Reproduces |
|---|---|
| (experts) | `runs/lgcn_L3_d64`, `runs/pinsage_sweep/lr3e-4`, `runs/gt_d64_L2` (only with `--retrain-experts`) |
| `popularity` | `runs/popularity` |
| `ease` | `runs/ease` |
| `moe_router` | `runs/moe`, including `val_router_tune.json` (`moe.train_router --eval-tune-all`) |
| `intents` | `runs/intents` |
| `score_matrices` | `runs/moe_scores` (needed by the next five) |
| `score_3exp_list`, `score_ease_bpr`, `score_ease_list`, `score_ease_list_t05`, `score_ease_pop_list` | `runs/moe_score_*` (PR #8's configs; `ease_pop_list` is the headline, test Recall@20 0.0979) |

- **Cost:** from the released checkpoints, 1 h 56 min on a Colab T4 (2026-12-09). The `moe_router` step took
  57 min, and EASE 16 min, since it runs on the CPU, which is slow on Colab's two cores. Retraining the experts adds a few hours.
  `comparison.json` is rewritten after every step, so an interrupted run keeps what it finished. The score-router steps hold up to four 2 GB matrices on the GPU.
- **Agreement** (measured on Colab, 2026-12-09):
  - Every deterministic step matches the committed run exactly, or to within 1e-5: the experts, popularity, EASE, the averages, the grid weights and the intent modes.
  - The learned routers' GPU training isn't deterministic. The headline MoE got test Recall@20 0.0968 against 0.0979, `ease_list`'s MoE 0.0942 against 0.0969, and `moe_router`'s MoE 0.0782 against 0.0791.
  - Every selection matched: each config's selected method, the headline as the validation winner across configs, and uniform as `runs/moe`'s validation winner.
  - Retrained experts would differ more. `runs/moe` was scored with the experts on CUDA and `runs/intents` on CPU; the device isn't one
  of the reproduced arguments.
- **Tested:** `tests/test_reproduce.py` checks every step's arguments against the committed `results.json`
  and runs every step end to end on the synthetic data. The notebook's §13 calls the same module.
