"""Intent-aware recommendation: route to different experts depending on what the user asks for.

This is an ADD-ON to ``moe.train_router`` (which optimises overall Recall@20). It uses the same frozen
experts, split, masks and val roles, and adds three user-facing modes:

    balanced   "no preference"          weights that maximise Recall@20 on ALL liked held-out books
    familiar   "more like my library"   weights that maximise Recall@20 on CONTINUATION books, i.e.
                                        books sharing an author or a series with the user's train books
    discover   "something new"          continuation books are filtered out, and the weights maximise
                                        Recall@20 on DISCOVERY books (all other liked books)

plus ``balanced_split``: two weightings, one for continuation books and one for the rest, chosen for
overall Recall@20. (On val, the graph transformer wins on continuation books and PinSAGE / LightGCN
on discovery books; this rule exploits that.)

Protocol (README invariants 11-13): every weighting is grid-searched on ``router_fit`` users, checked
on ``router_tune`` users, and test is evaluated ONCE with the chosen weights. Each mode is scored on
its own target type, and also with metrics that need no targets (they aren't sparse):
    continuation_share  share of continuation books in the top 20 (does the mode do what it says?)
    distinct_authors    distinct primary authors in the top 20 (diversity)
    novelty             mean popularity percentile of recommended books (0 = most popular)
    coverage            distinct books recommended to anyone / catalogue size

    python -m moe.intents --lightgcn runs/lgcn_L3_d64 --pinsage runs/pinsage_sweep/lr3e-4 \\
        --graph-transformer runs/gt_d64_L2 --device cuda --out runs/intents
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from common.metrics import per_user_metrics
from common.process import load_item_features, load_processed
from common.val_split import load_val_roles
from .candidates import expert_z_all
from .experts import load_experts

MODES = ("balanced", "familiar", "discover")
NEG_INF = -float("inf")


# ------------------------------------------------------------------ book / user structure (train only)
class Continuation:
    """For each user, which books share a primary author or a series with the user's history.
    History = TRAIN books for val evaluation; TRAIN + VAL books for test evaluation and serving
    (at test time the val books are already read: they are in seen_before_test).
    Code 0 (rare / unknown author or no series) never counts as shared."""

    def __init__(self, data: dict, feats: dict, include_val: bool = False):
        rows = [data["train_all"]] + ([data["val_rows"]] if include_val else [])
        user = np.concatenate([r["user"] for r in rows])
        item = np.concatenate([r["item"] for r in rows])
        self.n_items = data["n_items"]
        self.author = np.asarray(feats["author"], np.int64)
        self.series = np.asarray(feats["series"], np.int64)
        order = np.argsort(user, kind="stable")
        self.items = item[order]
        self.ptr = np.concatenate([[0], np.cumsum(np.bincount(user, minlength=data["n_users"]))])

    def mask(self, users) -> torch.Tensor:
        """[B, n_items] bool."""
        out = np.zeros((len(users), self.n_items), bool)
        for j, u in enumerate(users):
            books = self.items[self.ptr[u]:self.ptr[u + 1]]
            a = np.unique(self.author[books]); a = a[a > 0]
            s = np.unique(self.series[books]); s = s[s > 0]
            out[j] = np.isin(self.author, a) | np.isin(self.series, s)
        return torch.as_tensor(out)

    @staticmethod
    def split_targets(target_rows: sp.csr_matrix, mask: torch.Tensor) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """(continuation targets, discovery targets) for these users' rows, given their mask."""
        m = mask.numpy()
        coo = target_rows.tocoo()
        is_c = m[coo.row, coo.col]
        mk = lambda keep: sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=target_rows.shape)
        return mk(is_c), mk(~is_c)


def weight_grid(n_experts: int, step: float = 0.25) -> list[tuple[float, ...]]:
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 6)
    grid = [tuple(float(x) for x in w) for w in itertools.product(ticks, repeat=n_experts) if abs(sum(w) - 1) < 1e-6]
    uni = tuple([1.0 / n_experts] * n_experts)
    return grid + ([uni] if uni not in grid else [])


def mix(zf: torch.Tensor, w) -> torch.Tensor:
    return (zf * torch.as_tensor(w, dtype=zf.dtype)).sum(-1)


def _recall_rows(scores, target_rows, exclude_rows):
    """Per-user Recall@20 / Hit@20 for rows with >= 1 target (others: NaN)."""
    n = np.diff(target_rows.indptr)
    rec, hit = np.full(len(n), np.nan, np.float32), np.full(len(n), np.nan, np.float32)
    keep = np.flatnonzero(n > 0)
    if len(keep):
        m = per_user_metrics(scores[keep], target_rows[keep], exclude_rows[keep], ks=(20,))
        rec[keep], hit[keep] = m["recall@20"], m["hit@20"]
    return rec, hit


# ------------------------------------------------------------------ scoring passes
class IntentScorer:
    """Scores users once per batch with every expert, then evaluates any number of weightings."""

    def __init__(self, experts, data: dict, feats: dict, batch_users: int = 100):
        self.experts, self.data, self.batch = experts, data, batch_users
        self.cont = {"val": Continuation(data, feats), "test": Continuation(data, feats, include_val=True)}
        self.author = self.cont["val"].author
        self.E = len(experts)
        pos = np.asarray(data["train"].sum(0)).ravel()
        self.pop = torch.as_tensor(np.log1p(pos) / np.log1p(pos).max(), dtype=torch.float32)   # in [0, 1]

    def batches(self, users, split: str):
        excl, target = self.data[f"seen_before_{split}"], self.data[split]
        for s in range(0, len(users), self.batch):
            b = users[s:s + self.batch]
            z = expert_z_all(self.experts, b, excl[b])                  # [B, I, E], masked = -inf
            fin = torch.isfinite(z[..., 0])
            zf = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
            cmask = self.cont[split].mask(b)
            t_all = target[b]
            t_c, t_d = Continuation.split_targets(t_all, cmask)
            yield b, zf, fin, cmask, excl[b], t_all, t_c, t_d

    def score(self, spec: dict, zf, fin, cmask) -> torch.Tensor:
        """Scores for one mode spec:
           {"weights": w}                         weighted sum of standardised expert scores
           {"weights_cont": w1, "weights_other": w0}   separate weights for continuation books
           {"weights": w, "bonus": beta}          + beta for continuation books (explicit bonus)
           {"heuristic": "continuation_first"}    continuation books by popularity, then the rest
           optional "filter_continuation": True   continuation books removed"""
        if spec.get("heuristic") == "continuation_first":
            sc = self.pop[None].expand(len(cmask), -1) + 10.0 * cmask.float()
        elif "weights" in spec:
            sc = mix(zf, spec["weights"]) + spec.get("bonus", 0.0) * cmask.float()
        else:
            sc = torch.where(cmask, mix(zf, spec["weights_cont"]), mix(zf, spec["weights_other"]))
        sc = sc.masked_fill(~fin, NEG_INF)
        if spec.get("filter_continuation"):
            sc = sc.masked_fill(cmask, NEG_INF)
        return sc

    def bonus_pass(self, users, split: str, w, betas, log=print):
        """Per-user Recall@20 (all targets) of `w` + beta * continuation, for every beta."""
        out, pos = np.full((len(users), len(betas)), np.nan, np.float32), 0
        for b, zf, fin, cmask, ex, t_all, t_c, t_d in self.batches(users, split):
            for k, beta in enumerate(betas):
                out[pos:pos + len(b), k] = _recall_rows(self.score({"weights": w, "bonus": beta}, zf, fin, cmask),
                                                        t_all, ex)[0]
            pos += len(b)
        return out

    def grid_pass(self, users, split: str, grid, pair_grid: bool = True, log=print):
        """Per-user Recall@20 for every weighting and objective:
           all[k], cont[k] (no filter), disc[k] (continuation books filtered), split[k1, k0]."""
        K = len(grid)
        n = len(users)
        out = {"all": np.full((n, K), np.nan, np.float32), "cont": np.full((n, K), np.nan, np.float32),
               "disc": np.full((n, K), np.nan, np.float32)}
        if pair_grid:
            out["split"] = np.full((n, K, K), np.nan, np.float32)
        t0, pos = time.time(), 0
        for b, zf, fin, cmask, ex, t_all, t_c, t_d in self.batches(users, split):
            B = len(b)
            mixes = [mix(zf, w).masked_fill(~fin, NEG_INF) for w in grid]
            for k, sc in enumerate(mixes):
                out["all"][pos:pos + B, k] = _recall_rows(sc, t_all, ex)[0]
                out["cont"][pos:pos + B, k] = _recall_rows(sc, t_c, ex)[0]
                out["disc"][pos:pos + B, k] = _recall_rows(sc.masked_fill(cmask, NEG_INF), t_d, ex)[0]
            if pair_grid:
                for k1, k0 in itertools.product(range(K), range(K)):
                    sc = torch.where(cmask, mixes[k1], mixes[k0])
                    out["split"][pos:pos + B, k1, k0] = _recall_rows(sc, t_all, ex)[0]
            pos += B
            if pos % 1000 < B:
                log(f"[{split}] {pos}/{n} users ({time.time() - t0:.0f}s)")
        return out

    def evaluate_modes(self, users, split: str, modes: dict, book_pop_pct: np.ndarray, extra_scorers=None):
        """Full metrics for chosen weightings. modes: {name: spec}; spec = {"weights": w} or
        {"weights_cont": w1, "weights_other": w0}, optional "filter_continuation": True.
        extra_scorers: {name: fn(b, zf, fin) -> scores} (e.g. a trained router)."""
        names = list(modes) + list(extra_scorers or {})
        acc = {m: {k: [] for k in ("recall_all", "hit_all", "recall_cont", "hit_cont", "recall_disc", "hit_disc",
                                   "cont_share", "authors", "novelty")} for m in names}
        covered = {m: np.zeros(self.data["n_items"], bool) for m in names}
        author = self.author
        for b, zf, fin, cmask, ex, t_all, t_c, t_d in self.batches(users, split):
            for m in names:
                if m in modes:
                    sc = self.score(modes[m], zf, fin, cmask)
                else:
                    sc = extra_scorers[m](b, zf, fin).masked_fill(~fin, NEG_INF)
                for key, tg in (("all", t_all), ("cont", t_c), ("disc", t_d)):
                    r, h = _recall_rows(sc, tg, ex)
                    acc[m][f"recall_{key}"].append(r); acc[m][f"hit_{key}"].append(h)
                vals, top = torch.topk(sc, 20, dim=1)
                top, ok = top.numpy(), torch.isfinite(vals).numpy()   # a slot is real only if not filtered
                n_ok = np.maximum(ok.sum(1), 1)
                acc[m]["cont_share"].append((np.take_along_axis(cmask.numpy(), top, 1) & ok).sum(1) / n_ok)
                acc[m]["authors"].append(np.array([len(set(author[t[o]][author[t[o]] > 0])) for t, o in zip(top, ok)],
                                                  np.float32))
                acc[m]["novelty"].append(np.where(ok, book_pop_pct[top], 0).sum(1) / n_ok)
                covered[m][top[ok]] = True
        out = {}
        for m in names:
            d = {k: np.concatenate(v) for k, v in acc[m].items()}
            out[m] = {k: float(np.nanmean(v)) for k, v in d.items()}
            out[m]["n_users_with_cont_targets"] = int(np.isfinite(d["recall_cont"]).sum())
            out[m]["n_users_with_disc_targets"] = int(np.isfinite(d["recall_disc"]).sum())
            out[m]["coverage"] = float(covered[m].mean())
        return out


def popularity_percentile(data: dict) -> np.ndarray:
    """0 = most popular book (by train positives), 1 = least popular."""
    pos = np.asarray(data["train"].sum(0)).ravel()
    rank = np.argsort(np.argsort(-pos, kind="stable"), kind="stable")
    return rank / max(1, len(pos) - 1)


def choose(per_user: np.ndarray) -> int:
    """Index of the weighting with the best mean (NaN = user has no targets of that type)."""
    return int(np.nanargmax(np.nanmean(per_user, 0)))


BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def select_modes(fit: dict, grid, expert_names=None, bonus_fit=None) -> dict:
    """Pick each mode's weights on router_fit users. Also returns the baselines each mode must beat:
    uniform_filtered (is discover's gain the weights or the filter?), continuation_first (does
    familiar beat "same author / series first, by popularity"?), and each expert alone.
    bonus_fit: (betas, per-user recall [n, len(betas)]) for balanced + beta * continuation."""
    modes = {
        "balanced": {"weights": grid[choose(fit["all"])]},
        "familiar": {"weights": grid[choose(fit["cont"])]},
        "discover": {"weights": grid[choose(fit["disc"])], "filter_continuation": True},
    }
    if "split" in fit:
        K = len(grid)
        k = int(np.nanargmax(np.nanmean(fit["split"].reshape(len(fit["split"]), K * K), 0)))
        modes["balanced_split"] = {"weights_cont": grid[k // K], "weights_other": grid[k % K]}
    E = len(grid[0])
    uni = tuple([1.0 / E] * E)
    modes["uniform"] = {"weights": uni}
    modes["uniform_filtered"] = {"weights": uni, "filter_continuation": True}
    modes["continuation_first"] = {"heuristic": "continuation_first"}
    if bonus_fit is not None:
        betas, rec = bonus_fit
        modes["balanced_bonus"] = {"weights": modes["balanced"]["weights"], "bonus": float(betas[choose(rec)])}
    for k, n in enumerate(expert_names or []):
        modes[f"expert:{n}"] = {"weights": tuple(1.0 if j == k else 0.0 for j in range(E))}
    return modes


def tradeoff_curve(scorer: IntentScorer, users, split: str, w_fam, w_disc, alphas):
    """Interpolate weights familiar -> discover (no filter); report continuation / discovery / overall recall."""
    rows = {a: {"all": [], "cont": [], "disc": []} for a in alphas}
    for b, zf, fin, cmask, ex, t_all, t_c, t_d in scorer.batches(users, split):
        for a in alphas:
            w = (1 - a) * np.asarray(w_fam) + a * np.asarray(w_disc)
            sc = mix(zf, w).masked_fill(~fin, NEG_INF)
            for key, tg in (("all", t_all), ("cont", t_c), ("disc", t_d)):
                rows[a][key].append(_recall_rows(sc, tg, ex)[0])
    return [{"alpha": float(a), "weights": [float(x) for x in (1 - a) * np.asarray(w_fam) + a * np.asarray(w_disc)],
             **{f"recall_{k}": float(np.nanmean(np.concatenate(v))) for k, v in rows[a].items()}} for a in alphas]


class IntentRecommender:
    """Serving API: top-k books for users in a given mode. History = train + val books (everything
    the user has rated before the test period).

        rec = IntentRecommender(experts, data, feats, modes)      # modes from select_modes / results.json
        rec.recommend(np.array([42]), "discover", k=10)          # -> [[book ids]]
    """

    def __init__(self, experts, data: dict, feats: dict, modes: dict):
        self.scorer = IntentScorer(experts, data, feats)
        self.modes, self.data = modes, data

    @torch.no_grad()
    def recommend(self, users: np.ndarray, mode: str = "balanced", k: int = 20) -> np.ndarray:
        spec = self.modes[mode]
        users = np.asarray(users)
        z = expert_z_all(self.scorer.experts, users, self.data["seen_before_test"][users])
        fin = torch.isfinite(z[..., 0])
        zf = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
        cmask = self.scorer.cont["test"].mask(users)      # history = train + val books
        sc = self.scorer.score(spec, zf, fin, cmask)
        vals, top = torch.topk(sc, k, dim=1)
        return np.where(torch.isfinite(vals).numpy(), top.numpy(), -1)   # -1: fewer than k eligible books


# ------------------------------------------------------------------ CLI
def plot_tradeoff(curve, modes_val, path):
    import sys
    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:    # a script: no display needed. Don't switch a notebook's backend.
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([c["recall_cont"] for c in curve], [c["recall_disc"] for c in curve], "-o", ms=3, color="#4C72B0",
            label="familiar → discover weights")
    for name, mk, lab in (("familiar", "s", "familiar"), ("balanced", "o", "balanced"),
                          ("balanced_split", "D", "balanced_split"), ("uniform", "x", "uniform"),
                          ("discover", "^", "discover (filtered: x = 0 by construction)"),
                          ("uniform_filtered", "v", "uniform + filter (x = 0)")):
        if name in modes_val:
            m = modes_val[name]
            filled = "filter" not in lab
            ax.scatter(m["recall_cont"], m["recall_disc"], marker=mk, s=60, zorder=3, label=lab,
                       facecolors=None if filled else "none", edgecolors=None if filled else "#333333")
    ax.set_xlabel("Recall@20 on continuation books (same author / series)")
    ax.set_ylabel("Recall@20 on discovery books")
    ax.set_title("Intent trade-off (router_tune val users)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--lightgcn"); a("--pinsage"); a("--graph-transformer"); a("--ease")
    a("--processed-dir", default="data/processed")
    a("--grid-step", type=float, default=0.25)
    a("--no-split", action="store_true", help="skip the two-group balanced_split search (K^2 weightings)")
    a("--fit-users", type=int, default=4000, help="router_fit users for the grid search (0 = all)")
    a("--tune-users", type=int, default=0, help="router_tune users for the check and the curve (0 = all)")
    a("--test-users", type=int, default=0, help="test users (0 = all with targets)")
    a("--batch-users", type=int, default=100)
    a("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a("--seed", type=int, default=0)
    a("--out", default="runs/intents")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    runs = {k: v for k, v in (("lightgcn", args.lightgcn), ("pinsage", args.pinsage),
                              ("graph_transformer", args.graph_transformer), ("ease", args.ease)) if v}
    if len(runs) < 2:
        raise SystemExit("intent routing needs at least two experts")
    rng = np.random.default_rng(args.seed)
    data, feats = load_processed(args.processed_dir), load_item_features(args.processed_dir)
    roles = load_val_roles(data)
    experts = load_experts(runs, data, args.processed_dir, args.device)
    names = [e.name for e in experts]
    grid = weight_grid(len(experts), args.grid_step)
    scorer = IntentScorer(experts, data, feats, args.batch_users)
    pop_pct = popularity_percentile(data)

    def cap(u, n):
        return np.sort(u) if not n or n >= len(u) else np.sort(rng.choice(u, n, replace=False))

    has_test = np.flatnonzero(np.diff(data["test"].indptr) > 0)
    fit_u, tune_u = cap(roles["router_fit"], args.fit_users), cap(roles["router_tune"], args.tune_users)
    test_u = cap(has_test, args.test_users)
    print(f"experts {names}; grid {len(grid)} weightings; fit {len(fit_u)} / tune {len(tune_u)} / test {len(test_u)} users")

    fit = scorer.grid_pass(fit_u, "val", grid, pair_grid=not args.no_split)
    w_bal = grid[choose(fit["all"])]
    bonus = scorer.bonus_pass(fit_u, "val", w_bal, BETAS)          # beta for balanced + beta * continuation
    modes = select_modes(fit, grid, expert_names=names, bonus_fit=(BETAS, bonus))
    val = scorer.evaluate_modes(tune_u, "val", modes, pop_pct)
    curve = tradeoff_curve(scorer, tune_u, "val", modes["familiar"]["weights"], modes["discover"]["weights"],
                           np.linspace(0, 1, 11))
    test = scorer.evaluate_modes(test_u, "test", modes, pop_pct)          # evaluated once

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = {m: {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()} for m, s in modes.items()}
    res = {"model": "intents", "fingerprint": data["fingerprint"], "experts": runs, "expert_order": names,
           "args": vars(args), "n_fit_users": int(len(fit_u)), "n_tune_users": int(len(tune_u)),
           "n_test_users": int(len(test_u)), "modes": spec,
           "bonus_sweep_fit": {str(b): float(np.nanmean(bonus[:, k])) for k, b in enumerate(BETAS)},
           "continuation_history": {"val": "train", "test": "train + val"},
           "val_router_tune": val, "tradeoff_curve_val": curve, "test": test}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    plot_tradeoff(curve, val, out / "tradeoff_val.png")
    print("\nmode weights (" + ", ".join(names) + "):")
    for m, s in spec.items():
        print(f"  {m:15s} {s}")
    for split_name, r in (("val (router_tune)", val), ("test", test)):
        print(f"\n{split_name}: R@20 all / continuation / discovery | cont share, authors, novelty, coverage")
        for m, x in r.items():
            print(f"  {m:15s} {x['recall_all']:.4f} / {x['recall_cont']:.4f} / {x['recall_disc']:.4f} | "
                  f"{x['cont_share']:.2f}, {x['authors']:.1f}, {x['novelty']:.3f}, {x['coverage']:.3f}")
    print(f"\nwrote {out / 'results.json'} and {out / 'tradeoff_val.png'}")


if __name__ == "__main__":
    main()
