"""Full-catalogue evaluation of every method in ONE pass per user batch (shared protocol):
input history = train only; masks = data["seen_before_<split>"]; ground truth = data[split].

methods   expert:<name> (each expert alone), uniform (average of standardised scores),
          and every trained router passed in (e.g. "moe", "router_counts")
oracle    per user, the best single expert's Recall@20 (an upper bound for per-user routing)
buckets   Recall@20 per user-activity quintile (# train ratings)
gates     mean router weights on each user's top-20 recommendations, by book-popularity quintile
          and by user-activity quintile (the plot the report needs)
"""
from __future__ import annotations

import numpy as np
import torch

from common.metrics import KS, per_user_metrics, users_with_targets
from .candidates import expert_z_all
from .router import mix_scores, uniform_gates


def _quintile(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    edges = np.quantile(ref, [0.2, 0.4, 0.6, 0.8])
    return np.digitize(x, edges)


@torch.no_grad()
def router_scores(router, fb, users, z: torch.Tensor, avail: torch.Tensor, chunk: int = 2500):
    """Mixed scores and gates over the full catalogue. z [B, I, E] (masked = -inf)."""
    B, I, E = z.shape
    zf = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
    scores, gates = torch.empty(B, I), torch.empty(B, I, E)
    for a in range(0, I, chunk):
        items = torch.arange(a, min(a + chunk, I))[None].expand(B, -1)
        phi = fb.build(users, items, zf[:, a:a + chunk], avail)
        g = router(phi, avail)
        scores[:, a:a + chunk] = mix_scores(g, zf[:, a:a + chunk], avail)
        gates[:, a:a + chunk] = g
    return torch.where(torch.isfinite(z[..., 0]), scores, torch.full_like(scores, -float("inf"))), gates


@torch.no_grad()
def evaluate_methods(experts, routers: dict, data: dict, split: str, users=None, *, ks=KS,
                     batch_users: int = 128, z_cache: dict | None = None) -> dict:
    """routers: {"moe": (router, feature_builder), ...}. Returns metrics per method + analysis."""
    for r, _ in routers.values():
        r.eval()
    target, exclude = data[split], data[f"seen_before_{split}"]
    users = users_with_targets(target, users)
    if len(users) == 0:
        raise ValueError(f"no {split} users with targets to evaluate")
    names = [f"expert:{e.name}" for e in experts] + ["uniform"] + list(routers)
    assert 20 in ks, "Recall@20 drives model selection and the oracle"
    keys = [f"{x}@{k}" for k in ks for x in ("recall", "precision", "ndcg", "hit")]
    per = {m: {k: [] for k in keys} for m in names}
    n_train = np.bincount(data["train_all"]["user"], minlength=data["n_users"])
    book_pos = np.asarray(data["train"].sum(0)).ravel()
    book_q = torch.as_tensor(_quintile(book_pos, book_pos))
    gate_by_book = {m: np.zeros((5, len(experts))) for m in routers}
    gate_by_user = {m: np.zeros((5, len(experts))) for m in routers}
    cnt_book = {m: np.zeros(5) for m in routers}
    cnt_user = {m: np.zeros(5) for m in routers}
    user_q_all = _quintile(n_train[users], n_train[users_with_targets(target)])
    for s in range(0, len(users), batch_users):
        b = users[s:s + batch_users]
        tgt, ex = target[b], exclude[b]
        cached = z_cache.get(s) if z_cache is not None else None
        if cached is not None and np.array_equal(cached[0], b):      # keyed by offset, checked by user ids
            z = cached[1].float()
        else:
            z = expert_z_all(experts, b, ex).float()
        avail = torch.ones(len(b), len(experts), dtype=torch.bool)
        results = {f"expert:{e.name}": z[..., k] for k, e in enumerate(experts)}
        ug = uniform_gates(avail, 1)[:, 0]                                  # [B, E]
        zf = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
        uni = (zf * ug[:, None, :]).sum(-1)
        results["uniform"] = torch.where(torch.isfinite(z[..., 0]), uni, torch.full_like(uni, -float("inf")))
        uq = user_q_all[s:s + batch_users]
        for m, (router, fb) in routers.items():
            sc, g = router_scores(router, fb, b, z, avail)
            results[m] = sc
            top = torch.topk(sc, 20, dim=1).indices                          # [B, 20]
            gt = torch.gather(g, 1, top[..., None].expand(-1, -1, len(experts)))   # [B, 20, E]
            bq = book_q[top]
            for q in range(5):
                sel = bq == q
                gate_by_book[m][q] += gt[sel].sum(0).numpy()
                cnt_book[m][q] += int(sel.sum())
                us = torch.as_tensor(uq == q)
                gate_by_user[m][q] += gt[us].sum((0, 1)).numpy()
                cnt_user[m][q] += int(us.sum()) * 20
        for m, sc in results.items():
            pm = per_user_metrics(sc, tgt, ex, ks)
            for k in per[m]:
                per[m][k].append(pm[k])
    per = {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in per.items()}
    out = {"n_users": int(len(users)), "methods": {}}
    for m, d in per.items():
        out["methods"][m] = {k: float(v.mean()) for k, v in d.items()}
        out["methods"][m]["recall@20_by_user_activity_quintile"] = [
            float(d["recall@20"][user_q_all == q].mean()) if (user_q_all == q).any() else None for q in range(5)]
    exp_names = [f"expert:{e.name}" for e in experts]
    oracle = np.max(np.stack([per[m]["recall@20"] for m in exp_names]), 0)
    out["oracle_best_expert_per_user"] = {"recall@20": float(oracle.mean())}
    out["gates"] = {m: {"experts": [e.name for e in experts],
                        "by_book_popularity_quintile": (gate_by_book[m] / np.maximum(cnt_book[m], 1)[:, None]).tolist(),
                        "by_user_activity_quintile": (gate_by_user[m] / np.maximum(cnt_user[m], 1)[:, None]).tolist()}
                    for m in routers}
    return out
