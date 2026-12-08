"""Score-matrix MoE router: train over PRECOMPUTED frozen-expert scores and report test once.

    python -m moe.score_experts --lightgcn runs/<lgcn> --pinsage runs/<pinsage> \
        --graph-transformer runs/<gt> --out runs/moe_scores      # one [U x I] matrix per expert
    python -m moe.score_ease --out runs/moe_scores                # optional EASE expert
    python -m moe.train_score_router --scores runs/moe_scores --out runs/moe_score_ease_list \
        --experts lightgcn pinsage graph_transformer ease --init grid --loss listwise ...

A variant of moe.train_router (which scores experts on the fly): because every expert scores from
TRAIN history only, one score matrix per expert serves val and test, so router epochs are cheap.

1. Expert scores come from moe.score_experts (train history only). They are z-scored per user over
   the books that are rankable in the split (common.expert.standardize_per_user with the split mask).
2. Router data = VAL users. Candidates per user: every val-rated book (with stars) + random unrated
   books + hard negatives (top of the uniform expert average). Users come from the published val
   roles (common/val_split.py): fit on ``router_fit``, select epochs, grid weights and the reported
   method on full-ranking val Recall@20 of ``router_tune``. ``expert_select`` users are never used.
3. g(u, v) = softmax(MLP(x)) over experts; mixed score = sum_i g_i z_i.
   Inputs (train only): log user ratings, log user positives, user rating mean/std, user tag entropy,
   log book positives, book year bucket, the standardised expert scores and their disagreement.
   Loss: per-user BPR (val positives vs unrated/hard negatives and the user's 1-2 star val books)
   + 0.5 graded (rating gap >= 2) + load balancing + expert dropout.
   The 0.5 rating term of invariant 7 is omitted: only the graph transformer has a star head, so the
   mixed star distribution would just be its own (reported separately).
4. Test (masks train+val, all users with targets) through common.metrics.ranking_metrics for: each
   expert, the uniform average, learned global weights, a count-only router, the MoE, and an oracle
   best-expert-per-user upper bound. Plus per-bucket breakdowns and router weights vs counts.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.expert import standardize_per_user
from common.metrics import (KS, constant_rating_baselines, popularity_score_fn, ranking_metrics,
                            rating_metrics)
from common.process import DEFAULT_PROCESSED, load_item_features, load_processed
from common.val_split import load_val_roles

EXPERT_ORDER = ("lightgcn", "pinsage", "graph_transformer")
VAL_ROLES_SEED = 0   # the published split every expert was selected with; no flag, so it cannot drift


def check_scores_meta(meta: dict, experts, data: dict) -> None:
    """Refuse score matrices from another split, or from expert runs that didn't pick their checkpoint
    on expert_select users (README invariants 1, 11, 13). "pop" is computed here from train counts."""
    if meta.get("fingerprint") != data["fingerprint"]:
        raise ValueError(f"expert scores are for split {meta.get('fingerprint')}, not {data['fingerprint']}")
    for e in experts:
        if e == "pop":
            continue
        role = meta.get(e, {}).get("select_role")
        if role != "expert_select":
            raise ValueError(f"scores for {e!r} come from a run selected on {role!r} val users, not "
                             "'expert_select'; rescore with moe.score_experts / moe.score_ease / moe.score_rp3beta")


# ----------------------------------------------------------------------------------------- features
def user_book_features(data: dict, feats: dict):
    """Train-only side features. Returns (user [U, 5] z-scored, book [I, 1] z-scored, book year codes)."""
    U, I = data["n_users"], data["n_items"]
    tr = data["train_all"]
    n_all = np.bincount(tr["user"], minlength=U).astype(np.float64)
    n_pos = np.asarray(data["train"].sum(1)).ravel()
    r_sum = np.bincount(tr["user"], weights=tr["rating"], minlength=U)
    r_sq = np.bincount(tr["user"], weights=tr["rating"] ** 2, minlength=U)
    mean = r_sum / np.maximum(n_all, 1)
    std = np.sqrt(np.maximum(r_sq / np.maximum(n_all, 1) - mean ** 2, 0))
    # genre entropy: distribution of the user's train books over tags
    rated = sp.csr_matrix((np.ones(len(tr["user"]), np.float32), (tr["user"], tr["item"])), shape=(U, I))
    tag_mass = np.asarray((rated @ feats["tags"]).todense())
    p = tag_mass / np.maximum(tag_mass.sum(1, keepdims=True), 1e-12)
    ent = -(p * np.log(np.where(p > 0, p, 1))).sum(1)
    user = np.stack([np.log1p(n_all), np.log1p(n_pos), mean, std, ent], 1)
    book_pos = np.asarray(data["train"].sum(0)).ravel()
    book = np.log1p(book_pos)[:, None]
    z = lambda x: ((x - x.mean(0)) / (x.std(0) + 1e-6)).astype(np.float32)
    return z(user), z(book), feats["year_bucket"].astype(np.int64), n_all, book_pos


class Router(nn.Module):
    """g(u, v) over E experts. mode: 'full' | 'counts' (log user/book counts only) | 'global' (bias only)."""

    def __init__(self, n_experts: int, n_user_f: int, n_book_f: int, n_years: int, mode: str,
                 hidden: int = 64, dropout: float = 0.1, prior=None):
        super().__init__()
        self.mode, self.E = mode, n_experts
        # fixed prior logits: the untrained router mixes with softmax(prior) (uniform by default, or the
        # grid-searched weights with --init grid), so the router learns a residual around that mix
        w = torch.full((n_experts,), 1.0 / n_experts) if prior is None else torch.as_tensor(prior, dtype=torch.float32)
        self.register_buffer("prior", torch.log(w.clamp(min=1e-4)))
        if mode == "global":
            self.logits = nn.Parameter(torch.zeros(n_experts))
            return
        if mode == "counts":
            d_in = 2
        else:
            self.year = nn.Embedding(n_years, 8)
            d_in = n_user_f + n_book_f + 8 + n_experts + 1
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_experts))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)     # start at the uniform average

    def gates(self, z, uf, bf, year):
        """z [B, C, E] standardised scores, uf [B, Fu], bf [B, C, Fb], year [B, C] -> logits [B, C, E]."""
        B, C, E = z.shape
        if self.mode == "global":
            return (self.prior + self.logits).expand(B, C, E)
        if self.mode == "counts":
            x = torch.stack([uf[:, None, 0].expand(B, C), bf[..., 0]], -1)
        else:
            x = torch.cat([uf[:, None].expand(B, C, uf.shape[1]), bf, self.year(year), z,
                           z.std(-1, keepdim=True)], -1)
        return self.prior + self.mlp(x)

    def forward(self, z, uf, bf, year, drop_p: float = 0.0):
        logits = self.gates(z, uf, bf, year)
        if self.training and drop_p > 0:     # expert dropout, never all experts of one user
            drop = torch.rand(z.shape[0], 1, self.E, device=z.device) < drop_p
            drop &= ~drop.all(-1, keepdim=True)
            logits = logits.masked_fill(drop, float("-inf"))
        g = logits.softmax(-1)
        return (g * z).sum(-1), g


# --------------------------------------------------------------------------------------- scoring
class Scorer:
    """Holds the expert score matrices on the device and standardises rows with a split mask."""

    def __init__(self, scores_dir: Path, experts, data, device):
        pop = np.log1p(np.asarray(data["train"].sum(0)).ravel()).astype(np.float32)[None]
        self.S = [torch.from_numpy(pop if e == "pop" else np.load(scores_dir / f"{e}.npy", mmap_mode="r")[:]).to(device)
                  for e in experts]
        self.device = device
        self.masks = {"val": data["seen_before_val"], "test": data["seen_before_test"]}

    def z(self, users: np.ndarray, split: str) -> torch.Tensor:
        """[B, I, E] per-user standardised scores; masked (already rated) books get z = 0."""
        u = torch.as_tensor(users, device=self.device)
        ex = self.masks[split][users].tocoo()
        rankable = torch.ones(len(users), self.S[0].shape[1], dtype=torch.bool, device=self.device)
        rankable[torch.as_tensor(ex.row, device=self.device).long(),
                 torch.as_tensor(ex.col, device=self.device).long()] = False
        zs = [standardize_per_user(self.rows(k, u), rankable).masked_fill(~rankable, 0.0)
              for k in range(len(self.S))]
        return torch.stack(zs, -1)

    def rows(self, k: int, u: torch.Tensor) -> torch.Tensor:
        S = self.S[k]
        return S.expand(len(u), -1).clone() if S.shape[0] == 1 else S[u]


def make_mix_fn(scorer: Scorer, split: str, router: Router | None, side, weights=None):
    """score_fn(users) -> [B, I] for ranking_metrics. router=None: fixed weights (default uniform)."""
    uf, bf, year = side

    @torch.no_grad()
    def fn(users):
        z = scorer.z(users, split)
        if router is None:
            w = torch.full((z.shape[-1],), 1.0 / z.shape[-1], device=z.device) if weights is None \
                else torch.as_tensor(weights, dtype=torch.float32, device=z.device)
            return (z * w).sum(-1)
        u = torch.as_tensor(users, device=z.device)
        B = len(users)
        return router(z, uf[u], bf.expand(B, -1, -1), year.expand(B, -1))[0]
    return fn


def expert_fn(scorer: Scorer, k: int):
    return lambda users: scorer.rows(k, torch.as_tensor(users, device=scorer.device))


@torch.no_grad()
def per_user_metrics(score_fn, target, exclude, users, k=20, batch=512):
    """Per-user recall@k / ndcg@k (same definitions as common.metrics.ranking_metrics)."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    rec, nd = np.zeros(len(users)), np.zeros(len(users))
    for s in range(0, len(users), batch):
        b = users[s:s + batch]
        sc = score_fn(b).float().clone()
        ex = exclude[b].tocoo()
        sc[torch.as_tensor(ex.row).long().to(sc.device), torch.as_tensor(ex.col).long().to(sc.device)] = -torch.inf
        top = torch.topk(sc, k, 1).indices.cpu().numpy()
        tgt = target[b]
        h = np.take_along_axis(tgt.toarray(), top, 1)
        n = np.diff(tgt.indptr)
        idcg = np.cumsum(disc)[np.minimum(n, k) - 1]
        rec[s:s + len(b)] = h.sum(1) / n
        nd[s:s + len(b)] = (h * disc).sum(1) / idcg
    return rec, nd


# ------------------------------------------------------------------------------------ candidates
def build_candidates(data, scorer: Scorer, users, n_rand, n_hard, hard_pool, rng, batch=512, mix_w=None):
    """Per val user: all val-rated books (stars), n_rand random unrated rankable books, n_hard books
    sampled from the top `hard_pool` of the uniform average that the user did not rate in val.
    Returns padded tensors cand [N, C], rating [N, C] (0 = unrated negative), valid [N, C], Z [N, C, E],
    hard [N, C] (True for the hard negatives, used by the curriculum)."""
    vr = data["val_rows"]
    order = np.lexsort((vr["t"], vr["user"]))
    vu, vi, vs = vr["user"][order], vr["item"][order], vr["rating"][order]
    ptr = np.r_[0, np.cumsum(np.bincount(vu, minlength=data["n_users"]))]
    seen = data["seen_before_val"]
    I = data["n_items"]
    rows_c, rows_r, rows_h = [], [], []
    Z_out = []
    for s in range(0, len(users), batch):
        b = users[s:s + batch]
        z = scorer.z(b, "val")                               # [B, I, E]
        avg = z.mean(-1) if mix_w is None else z @ torch.as_tensor(mix_w, dtype=z.dtype, device=z.device)
        blocked = torch.zeros_like(avg, dtype=torch.bool)
        ex = seen[b].tocoo()
        blocked[torch.as_tensor(ex.row, device=avg.device).long(), torch.as_tensor(ex.col, device=avg.device).long()] = True
        for k, u in enumerate(b):
            blocked[k, torch.as_tensor(vi[ptr[u]:ptr[u + 1]], device=avg.device).long()] = True
        top = torch.topk(avg.masked_fill(blocked, -torch.inf), hard_pool, 1).indices.cpu().numpy()
        blocked_np = blocked.cpu().numpy()
        cand_b = []
        for k, u in enumerate(b):
            items, stars = vi[ptr[u]:ptr[u + 1]], vs[ptr[u]:ptr[u + 1]]
            hard = rng.choice(top[k], n_hard, replace=False) if n_hard else np.zeros(0, np.int64)
            rand = rng.integers(0, I, n_rand * 3)
            rand = rand[~blocked_np[k, rand] & ~np.isin(rand, hard)]
            rand = rng.permutation(np.unique(rand))[:n_rand]   # unique() sorts: permute so low ids aren't favoured
            c = np.concatenate([items, hard, rand])
            r = np.concatenate([stars, np.zeros(len(hard) + len(rand), np.int64)])
            h = np.concatenate([np.zeros(len(items), bool), np.ones(len(hard), bool), np.zeros(len(rand), bool)])
            rows_c.append(c)
            rows_r.append(r)
            rows_h.append(h)
            cand_b.append(c)
        C = max(len(c) for c in cand_b)
        idx = np.zeros((len(b), C), np.int64)
        for k, c in enumerate(cand_b):
            idx[k, :len(c)] = c
        Z_out.append(torch.gather(z, 1, torch.as_tensor(idx, device=z.device)[..., None].expand(-1, -1, z.shape[-1])).cpu())
    C = max(len(c) for c in rows_c)
    N = len(rows_c)
    cand = np.zeros((N, C), np.int64)
    rating = np.zeros((N, C), np.int64)
    valid = np.zeros((N, C), bool)
    hardm = np.zeros((N, C), bool)
    Z = torch.zeros(N, C, len(scorer.S))
    pos = 0
    for zb in Z_out:
        Z[pos:pos + zb.shape[0], :zb.shape[1]] = zb
        pos += zb.shape[0]
    for k, (c, r, h) in enumerate(zip(rows_c, rows_r, rows_h)):
        cand[k, :len(c)], rating[k, :len(r)], valid[k, :len(c)], hardm[k, :len(h)] = c, r, True, h
    return torch.as_tensor(cand), torch.as_tensor(rating), torch.as_tensor(valid), Z, torch.as_tensor(hardm)


def router_loss(s, rating, valid, pos_thr, dislike_thr, w_graded, min_gap, kind="bpr", tau=1.0):
    """Per-user ranking loss (positives vs unrated + 1-2 star) + w_graded * graded pairs, averaged over
    users. kind="bpr": pairwise softplus. kind="listwise": per positive, sampled softmax cross-entropy
    against all of the user's negatives at temperature tau (closer to top-K recall than BPR)."""
    pos = (rating >= pos_thr) & valid
    neg = ((rating == 0) | (rating <= dislike_thr)) & valid
    diff = s[:, :, None] - s[:, None, :]                       # [B, C, C] i over j
    pair = pos[:, :, None] & neg[:, None, :]
    lp = F.softplus(-diff)
    n_pair = pair.sum((1, 2))
    has = n_pair > 0
    if kind == "listwise":
        st = s / tau
        neg_lse = st.masked_fill(~neg, -torch.inf).logsumexp(1, keepdim=True)       # [B, 1]
        ce = torch.logaddexp(st, neg_lse) - st                                       # [B, C]
        n_pos = pos.sum(1)
        hp = (n_pos > 0) & torch.isfinite(neg_lse[:, 0])
        bpr = ((ce * pos).sum(1) / n_pos.clamp(min=1))[hp].mean()
    else:
        bpr = ((lp * pair).sum((1, 2)) / n_pair.clamp(min=1))[has].mean()
    rated = (rating > 0) & valid
    gap = rating[:, :, None] - rating[:, None, :]
    gpair = rated[:, :, None] & rated[:, None, :] & (gap >= min_gap)
    ng = gpair.sum((1, 2))
    hg = ng > 0
    graded = ((lp * gpair).sum((1, 2)) / ng.clamp(min=1))[hg].mean() if hg.any() else s.new_zeros(())
    return bpr + w_graded * graded, bpr.item(), graded.item()


def hard_keep_frac(ep: int, curriculum_epochs: int) -> float:
    """Curriculum: share of the hard negatives used in epoch `ep`. Ramps linearly from 0 at epoch 1 to
    1 at epoch curriculum_epochs + 1, so early epochs see only random (easy) negatives. 0 = no curriculum."""
    if curriculum_epochs <= 0:
        return 1.0
    return min(1.0, (ep - 1) / curriculum_epochs)


def train_router(mode, tr, side, args, scorer, data, sel_users, device, log):
    cand, rating, valid, Z, hardm = tr
    uf, bf, year = side
    tr_users = args._fit_users
    router = Router(Z.shape[-1], uf.shape[1], bf.shape[1], int(year.max()) + 1, mode,
                    hidden=args.hidden, prior=args._prior).to(device)
    opt = torch.optim.AdamW(router.parameters(), lr=args.lr if mode != "global" else 0.05,
                            weight_decay=args.weight_decay)
    N = cand.shape[0]
    rng = np.random.default_rng(args.seed)
    sel_sample = sel_users
    # epoch 0 = the untrained router (the uniform average, or the grid mix with --init grid): a selection
    # candidate, so training can never make the selected router worse than that on the selection users
    router.eval()
    val0 = ranking_metrics(make_mix_fn(scorer, "val", router, side), data["val"], data["seen_before_val"],
                           users=sel_sample, batch_size=256)
    best, best_ep = val0["recall@20"], 0
    best_state = {k: v.detach().clone() for k, v in router.state_dict().items()}
    hist = [{"epoch": 0, "sel_val_recall@20": val0["recall@20"], "sel_val_ndcg@20": val0["ndcg@20"]}]
    log(f"[{mode}] ep 0 ({args.init} init) | sel val R@20={val0['recall@20']:.4f} N@20={val0['ndcg@20']:.4f} *")
    for ep in range(1, args.epochs + 1):
        router.train()
        perm = rng.permutation(N)
        keep = hard_keep_frac(ep, args.curriculum_epochs)
        tot, tb, tg, tl, nb = 0.0, 0.0, 0.0, 0.0, 0
        for s in range(0, N, args.batch_size):
            b = perm[s:s + args.batch_size]
            c, r, v, z, h = (x[b].to(device) for x in (cand, rating, valid, Z, hardm))
            if keep < 1.0:      # drop a (1 - keep) share of the hard negatives for this batch
                v = v & ~(h & (torch.rand(h.shape, device=device) >= keep))
            u = torch.as_tensor(tr_users[b], device=device)
            mixed, g = router(z, uf[u], bf[c], year[c], drop_p=args.expert_dropout)
            loss, lb_bpr, lb_g = router_loss(mixed.masked_fill(~v, 0.0), r, v, data["positive_threshold"],
                                             2, args.w_graded, 2, kind=args.loss, tau=args.tau)
            gm = (g * v[..., None]).sum((0, 1)) / v.sum()
            lb = args.balance * g.shape[-1] * (gm ** 2).sum()
            opt.zero_grad()
            (loss + lb).backward()
            opt.step()
            tot += loss.item(); tb += lb_bpr; tg += lb_g; tl += lb.item(); nb += 1
        router.eval()
        val = ranking_metrics(make_mix_fn(scorer, "val", router, side), data["val"], data["seen_before_val"],
                              users=sel_sample, batch_size=256)
        rec = {"epoch": ep, "loss": tot / nb, "bpr": tb / nb, "graded": tg / nb, "balance": tl / nb,
               "hard_keep": keep, "sel_val_recall@20": val["recall@20"], "sel_val_ndcg@20": val["ndcg@20"]}
        hist.append(rec)
        mark = ""
        if val["recall@20"] > best:
            best, best_ep, mark = val["recall@20"], ep, " *"
            best_state = {k: v.detach().clone() for k, v in router.state_dict().items()}
        log(f"[{mode}] ep {ep} hard={keep:.2f} loss={rec['loss']:.4f} bpr={rec['bpr']:.4f} "
            f"graded={rec['graded']:.4f} | sel val R@20={val['recall@20']:.4f} N@20={val['ndcg@20']:.4f}{mark}")
        if ep > args.curriculum_epochs and ep - best_ep >= args.patience:   # no early stop mid-ramp
            break
    router.load_state_dict(best_state)
    router.eval()
    return router, {"best_epoch": best_ep, "best_sel_val_recall@20": best, "history": hist}


@torch.no_grad()
def grid_search_weights(scorer, data, sel_users, n_experts, step, log, batch=512):
    """Global mixing weights by exhaustive search over the simplex (grid `step`), maximising full-ranking
    Recall@20 on the selection users (NDCG@20 breaks ties). No gradient training, no sampled negatives."""
    zs = torch.cat([scorer.z(sel_users[s:s + batch], "val") for s in range(0, len(sel_users), batch)])
    fn = lambda w: (lambda users: zs[torch.as_tensor(np.searchsorted(sel_users, users), device=zs.device)] @ w)
    n = int(round(1 / step))
    grid = [np.array(c, np.float32) / n for c in _compositions(n, n_experts)]
    best_key, best_w, rows = (-1.0, -1.0), None, []
    for w in grid:
        m = ranking_metrics(fn(torch.as_tensor(w, device=zs.device)), data["val"], data["seen_before_val"],
                            users=sel_users, batch_size=1024, ks=(20,))
        rows.append({"weights": w.round(4).tolist(), "recall@20": m["recall@20"], "ndcg@20": m["ndcg@20"]})
        if (m["recall@20"], m["ndcg@20"]) > best_key:
            best_key, best_w = (m["recall@20"], m["ndcg@20"]), w
    del zs
    log(f"[grid] {len(grid)} weight vectors (step {step}); best {best_w.round(3).tolist()} "
        f"sel val R@20={best_key[0]:.4f} N@20={best_key[1]:.4f}")
    return best_w, {"step": step, "best_weights": best_w.tolist(), "best_sel_val_recall@20": best_key[0],
                    "best_sel_val_ndcg@20": best_key[1], "all": rows}


def _compositions(n, k):
    """All k-tuples of non-negative ints summing to n."""
    if k == 1:
        yield (n,)
        return
    for i in range(n + 1):
        for rest in _compositions(n - i, k - 1):
            yield (i,) + rest


# ------------------------------------------------------------------------------------------ main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--processed-dir", default=str(DEFAULT_PROCESSED))
    a("--scores", default="runs/moe_scores")
    a("--out", default="runs/moe_score")
    a("--experts", nargs="+", default=list(EXPERT_ORDER))
    a("--n-rand", type=int, default=50)
    a("--n-hard", type=int, default=50)
    a("--hard-pool", type=int, default=200)
    a("--epochs", type=int, default=30)
    a("--patience", type=int, default=5)
    a("--batch-size", type=int, default=256)
    a("--lr", type=float, default=1e-3)
    a("--weight-decay", type=float, default=1e-4)
    a("--hidden", type=int, default=64)
    a("--balance", type=float, default=0.01)
    a("--expert-dropout", type=float, default=0.1)
    a("--curriculum-epochs", type=int, default=0,
      help="ramp hard negatives in linearly over this many epochs (0 = all hard negatives from epoch 1)")
    a("--grid-step", type=float, default=0.05, help="simplex grid step for the searched global weights")
    a("--grid-split", choices=["half", "shared"], default="half",
      help="half: grid-search the global weights on a fixed half of router_tune and select epochs and the "
           "method on the other half; shared: use all of router_tune for both (in-sample for the grid mix)")
    a("--sel-users", type=int, default=0, help="cap on held-out val users used for selection (0 = all)")
    a("--init", choices=["uniform", "grid"], default="uniform",
      help="routers start from the uniform mix or the grid-searched global weights (learned residual)")
    a("--loss", choices=["bpr", "listwise"], default="bpr")
    a("--tau", type=float, default=1.0, help="listwise softmax temperature")
    a("--w-graded", type=float, default=0.5)
    a("--seed", type=int, default=0)
    a("--debug-users", type=int, default=0, help="DEBUG ONLY: subsample val and test users")
    a("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")
    t0 = time.time()

    def log(msg):
        line = f"[{time.time() - t0:7.0f}s] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    data = load_processed(args.processed_dir)
    meta = json.loads((Path(args.scores) / "meta.json").read_text())
    check_scores_meta(meta, args.experts, data)
    feats = load_item_features(args.processed_dir)
    uf_np, bf_np, year_np, n_user_ratings, book_pos = user_book_features(data, feats)
    side = (torch.as_tensor(uf_np, device=device), torch.as_tensor(bf_np, device=device),
            torch.as_tensor(year_np, device=device))
    scorer = Scorer(Path(args.scores), args.experts, data, device)
    log(f"loaded {len(args.experts)} expert score matrices, fingerprint {data['fingerprint']}")

    # published val roles: fit on router_fit, select on router_tune (never expert_select) -------
    roles = load_val_roles(data, VAL_ROLES_SEED)
    fit_users, sel_users = roles["router_fit"], roles["router_tune"]
    val_users = np.flatnonzero(np.diff(data["val"].indptr) > 0)
    if args.grid_split == "half":
        # fixed split (independent of --seed), so every config grid-searches on the same users
        perm = np.random.default_rng(12345).permutation(sel_users)
        grid_users, sel_users = np.sort(perm[:len(perm) // 2]), np.sort(perm[len(perm) // 2:])
    else:
        grid_users = sel_users
    if args.sel_users:
        sel_users = np.sort(rng.choice(sel_users, min(args.sel_users, len(sel_users)), replace=False))
    if args.debug_users:
        fit_users = np.sort(rng.choice(fit_users, min(args.debug_users, len(fit_users)), replace=False))
        sel_users = np.sort(rng.choice(sel_users, min(args.debug_users // 4, len(sel_users)), replace=False))
        grid_users = np.sort(rng.choice(grid_users, min(args.debug_users // 4, len(grid_users)), replace=False))
    log(f"val users with targets: {len(val_users):,} -> router_fit {len(fit_users):,} / router_tune: "
        f"grid {len(grid_users):,}, select {len(sel_users):,} ({args.grid_split}) "
        f"(expert_select {len(roles['expert_select']):,} unused)")

    grid_w, grid_info = grid_search_weights(scorer, data, grid_users, len(args.experts), args.grid_step, log)
    args._prior = grid_w if args.init == "grid" else None
    tr = build_candidates(data, scorer, fit_users, args.n_rand, args.n_hard, args.hard_pool, rng,
                          mix_w=args._prior)
    args._fit_users = fit_users
    log(f"router candidates: {tuple(tr[0].shape)}, positives/user "
        f"{((tr[1] >= data['positive_threshold']) & tr[2]).sum(1).float().mean():.1f}")

    # routers -----------------------------------------------------------------------------------
    routers, router_info = {}, {}
    for mode in ("global", "counts", "full"):
        routers[mode], router_info[mode] = train_router(mode, tr, side, args, scorer, data, sel_users, device, log)
    gw = (routers["global"].prior + routers["global"].logits).softmax(-1).tolist()
    log("global weights: " + ", ".join(f"{e}={w:.3f}" for e, w in zip(args.experts, gw)))
    torch.save({**{m: r.state_dict() for m, r in routers.items()}, "grid_weights": grid_w}, out / "routers.pt")

    # TEST, once ---------------------------------------------------------------------------------
    T, X = data["test"], data["seen_before_test"]
    test_users = np.flatnonzero(np.diff(T.indptr) > 0)
    if args.debug_users:
        test_users = np.sort(rng.choice(test_users, min(args.debug_users, len(test_users)), replace=False))
    tu = None if not args.debug_users else test_users
    methods = {}
    for k, e in enumerate(args.experts):
        methods[f"expert:{e}"] = expert_fn(scorer, k)
    # name -> (router, fixed weights); router None + weights None = uniform average
    mixes = {"uniform_avg": (None, None), "router:grid": (None, grid_w),
             "router:global": (routers["global"], None), "router:counts": (routers["counts"], None),
             "moe": (routers["full"], None)}
    for name, (r, w) in mixes.items():
        methods[name] = make_mix_fn(scorer, "test", r, side, weights=w)
    results, val_sel = {}, {}
    for name, fn in methods.items():
        results[name] = ranking_metrics(fn, T, X, batch_size=256, users=tu)
        vfn = fn if name.startswith("expert:") else make_mix_fn(scorer, "val", *mixes[name][:1], side,
                                                                weights=mixes[name][1])
        val_sel[name] = ranking_metrics(vfn, data["val"], data["seen_before_val"], users=sel_users,
                                        batch_size=256)
        log(f"TEST {name:24s} R@20={results[name]['recall@20']:.4f} N@20={results[name]['ndcg@20']:.4f} "
            f"| sel-val R@20={val_sel[name]['recall@20']:.4f}")
    sel_name = max(val_sel, key=lambda n: (val_sel[n]["recall@20"], val_sel[n]["ndcg@20"]))
    results["selected"] = {"method": sel_name, **results[sel_name]}
    log(f"SELECTED by sel-val R@20: {sel_name} -> TEST R@20={results[sel_name]['recall@20']:.4f} "
        f"N@20={results[sel_name]['ndcg@20']:.4f}")
    results["mostpop"] = ranking_metrics(popularity_score_fn(data, device), T, X, batch_size=256, users=tu)

    # per-user metrics: oracle + buckets ----------------------------------------------------------
    per_user = {name: per_user_metrics(fn, T, X, test_users) for name, fn in methods.items()}
    exp_names = [f"expert:{e}" for e in args.experts]
    R = np.stack([per_user[n][0] for n in exp_names], 1)
    Nd = np.stack([per_user[n][1] for n in exp_names], 1)
    best = np.argmax(R + 1e-6 * Nd, 1)          # best recall@20, ndcg@20 breaks ties
    key = R + 1e-6 * Nd
    differ = key.max(1) > key.min(1)
    results["oracle_best_expert_per_user"] = {
        "recall@20": float(R[np.arange(len(best)), best].mean()),
        "ndcg@20": float(Nd[np.arange(len(best)), best].mean()),
        "share_best_where_experts_differ": {e: float((best[differ] == k).mean()) for k, e in enumerate(args.experts)},
        "frac_users_experts_differ": float(differ.mean()),
        "n_users": int(len(test_users)), "note": "per user, the expert with the best test recall@20 (ndcg tiebreak)"}

    edges = [0, 40, 80, 120, 161]
    nb = n_user_ratings[test_users]
    buckets = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (nb >= lo) & (nb < hi)
        if not m.any():
            continue                                  # no users here: skip rather than write NaN
        buckets[f"train_ratings_{lo}-{hi - 1}"] = {"n_users": int(m.sum()), **{
            name: {"recall@20": float(per_user[name][0][m].mean()), "ndcg@20": float(per_user[name][1][m].mean())}
            for name in per_user}}

    # router weights vs counts, on test target pairs ---------------------------------------------
    full = routers["full"]
    gates_rows = []
    with torch.no_grad():
        for s in range(0, len(test_users), 512):
            b = test_users[s:s + 512]
            z = scorer.z(b, "test")
            sub = T[b].tocoo()
            u = torch.as_tensor(b, device=device)
            _, g = full(z, side[0][u], side[1].expand(len(b), -1, -1), side[2].expand(len(b), -1))
            gg = g[torch.as_tensor(sub.row, device=device).long(), torch.as_tensor(sub.col, device=device).long()].cpu().numpy()
            gates_rows.append((b[sub.row], sub.col, gg))
    gu = np.concatenate([x[0] for x in gates_rows]); gi = np.concatenate([x[1] for x in gates_rows])
    gg = np.concatenate([x[2] for x in gates_rows])
    gate_by_user = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (n_user_ratings[gu] >= lo) & (n_user_ratings[gu] < hi)
        if not m.any():
            continue
        gate_by_user[f"train_ratings_{lo}-{hi - 1}"] = dict(zip(args.experts, gg[m].mean(0).round(4).tolist()))
    bedges = [0, 50, 200, 1000, 5000, 10 ** 9]
    gate_by_book = {}
    for lo, hi in zip(bedges[:-1], bedges[1:]):
        m = (book_pos[gi] >= lo) & (book_pos[gi] < hi)
        if m.any():
            gate_by_book[f"book_train_pos_{lo}-{hi - 1 if hi < 10 ** 9 else 'max'}"] = {
                "n_pairs": int(m.sum()), **dict(zip(args.experts, gg[m].mean(0).round(4).tolist()))}

    # star predictions (graph transformer is the only expert with a rating head) ------------------
    stars = {}
    for split in ("val", "test"):
        f = Path(args.scores) / f"gt_stars_{split}.npz"
        if f.exists():
            z = np.load(f)
            stars[split] = {**rating_metrics(z["expected"], data[f"{split}_rows"]["rating"], z["argmax"]),
                            **constant_rating_baselines(data, split)}

    res = {"model": "moe", "fingerprint": data["fingerprint"], "experts": args.experts,
           "expert_runs": {e: meta.get(e, {}).get("run_dir") for e in args.experts},
           "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
           "fit_role": "router_fit", "select_role": "router_tune",
           "n_fit_users": int(len(fit_users)), "n_sel_users": int(len(sel_users)),
           "grid_split": args.grid_split, "n_grid_users": int(len(grid_users)),
           "routers": router_info, "global_weights": dict(zip(args.experts, gw)),
           "grid_weights": dict(zip(args.experts, grid_w.tolist())), "grid_search": grid_info,
           "test": results, "sel_val": val_sel, "test_by_user_bucket": buckets,
           "router_weights_by_user_bucket": gate_by_user, "router_weights_by_book_bucket": gate_by_book,
           "rating_metrics_graph_transformer": stars,
           "notes": ["LightGCN: plain BPR, uniform negatives; PinSAGE: item-item max-margin loss.",
                     "Router loss (BPR or listwise, 1-2 star val books as negatives) is not "
                     "common.losses.shared_objective and has no rating term: only the graph "
                     "transformer has a star head.",
                     "Router fits on router_fit and selects on router_tune (published val roles); every "
                     "expert in expert_runs (EASE included) selected on expert_select.",
                     "grid_split=half: grid weights are searched on one fixed half of router_tune; epochs "
                     "and the reported method are picked on the other half (sel_val). grid_split=shared "
                     "uses all of router_tune for both, which favours the epoch-0 (grid) mix.",
                     "router_weights_by_* average the gates over test TARGET pairs; moe.evaluate "
                     "averages over each user's top-20 recommendations. Not directly comparable."]}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    log(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
