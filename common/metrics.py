"""Shared evaluation. Every expert and the MoE report metrics through these functions.

ranking_metrics is adapted from Bryan's lightgcn/metrics.py (full ranking over all books,
already-seen books masked). Use it with the masks from common.process.load_processed():

    data = load_processed()
    val  = ranking_metrics(score_fn, data["val"],  data["seen_before_val"])
    test = ranking_metrics(score_fn, data["test"], data["seen_before_test"])   # masks train AND val

score_fn(user_ids: np.ndarray) -> torch.Tensor [len(user_ids), n_items] (higher = better). It must only
use train data as input history.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.sparse as sp
import torch

KS = (10, 20, 50)


METRICS = ("recall", "precision", "ndcg", "hit")


def mask_scores(scores: torch.Tensor, exclude_rows: sp.csr_matrix) -> torch.Tensor:
    """Copy of ``scores`` [B, I] with already-seen books (rows of the exclude CSR) set to -inf."""
    scores = scores.float().clone()
    ex = exclude_rows.tocoo()
    r, c = (torch.from_numpy(x).long().to(scores.device) for x in (ex.row, ex.col))
    scores[r, c] = -torch.inf
    return scores


def per_user_metrics(scores: torch.Tensor, target_rows: sp.csr_matrix, exclude_rows: sp.csr_matrix,
                     ks=KS) -> dict[str, np.ndarray]:
    """Per-user Recall/Precision/NDCG/Hit@K for one batch. ``scores`` [B, I] for the users whose rows
    are ``target_rows`` / ``exclude_rows`` (every row must have >= 1 target)."""
    assert scores.shape == target_rows.shape == exclude_rows.shape, "score every book for every user"
    kmax = max(ks)
    discounts = 1.0 / np.log2(np.arange(2, kmax + 2))
    top = torch.topk(mask_scores(scores, exclude_rows), kmax, dim=1).indices.cpu().numpy()
    hits = np.take_along_axis(target_rows.toarray(), top, axis=1).astype(np.float32)   # (B, kmax)
    n_tgt = np.diff(target_rows.indptr).astype(np.float32)
    assert (n_tgt > 0).all()
    out = {}
    for k in ks:
        h = hits[:, :k]
        nh = h.sum(1)
        idcg = np.cumsum(discounts[:k])[np.minimum(n_tgt, k).astype(int) - 1]
        out[f"recall@{k}"] = nh / n_tgt
        out[f"precision@{k}"] = nh / k
        out[f"ndcg@{k}"] = (h * discounts[:k]).sum(1) / idcg
        out[f"hit@{k}"] = (nh > 0).astype(np.float32)
    return out


def users_with_targets(target: sp.csr_matrix, users: np.ndarray | None = None) -> np.ndarray:
    has_target = np.diff(target.indptr) > 0
    return np.flatnonzero(has_target) if users is None else np.asarray(users)[has_target[users]]


def ranking_metrics(score_fn: Callable[[np.ndarray], torch.Tensor], target: sp.csr_matrix,
                    exclude: sp.csr_matrix, ks=KS, batch_size: int = 1024,
                    users: np.ndarray | None = None, return_per_user: bool = False) -> dict:
    """Recall/Precision/NDCG/HitRate@K averaged over users with >= 1 target.

    target   held-out positives (data["val"] or data["test"])
    exclude  books that must never be recommended (data["seen_before_val"] / ["seen_before_test"])
    users    optional subset of users to evaluate (e.g. a random sample for fast per-epoch val)
    return_per_user  also return {"users": ids, "<metric>@<k>": per-user array} under "per_user"
    """
    assert target.shape == exclude.shape
    users = users_with_targets(target, users)
    parts: dict[str, list] = {f"{m}@{k}": [] for k in ks for m in METRICS}
    for s in range(0, len(users), batch_size):
        b = users[s: s + batch_size]
        m = per_user_metrics(score_fn(b), target[b], exclude[b], ks)
        for key, v in m.items():
            parts[key].append(v)
    per = {k: (np.concatenate(v) if v else np.zeros(0, np.float32)) for k, v in parts.items()}
    out = {k: float(v.mean()) if len(v) else 0.0 for k, v in per.items()}
    out["n_users"] = int(len(users))
    if return_per_user:
        out["per_user"] = {"users": users, **per}
    return out


def rating_metrics(pred: np.ndarray, rating: np.ndarray, pred_class: np.ndarray | None = None) -> dict:
    """RMSE of predicted (expected) stars and, if given, accuracy of the predicted star class.
    Computed on ALL held-out ratings of the split (data["val_rows"] / data["test_rows"])."""
    pred, rating = np.asarray(pred, np.float64), np.asarray(rating, np.float64)
    out = {"rmse": float(np.sqrt(((pred - rating) ** 2).mean())), "n_ratings": int(len(rating))}
    if pred_class is not None:
        out["rating_acc"] = float((np.asarray(pred_class) == rating).mean())
    return out


def popularity_score_fn(data: dict, device="cpu") -> Callable[[np.ndarray], torch.Tensor]:
    """MostPop baseline: score = number of positive TRAIN interactions (never Goodreads' counters)."""
    pop = torch.as_tensor(np.asarray(data["train"].sum(0)).ravel(), dtype=torch.float32, device=device)
    # clone(): callers such as lightgcn/metrics.evaluate write -inf into the result in place, which
    # would otherwise corrupt the shared popularity vector through the broadcast view.
    return lambda b: pop.expand(len(b), -1).clone()


def constant_rating_baselines(data: dict, split: str) -> dict:
    """Predict the train mean (RMSE) / the train majority star (accuracy)."""
    tr = data["train_all"]["rating"]
    held = data[f"{split}_rows"]["rating"]
    mode = np.bincount(tr).argmax()
    return {"rmse_const_mean": float(np.sqrt(((held - tr.mean()) ** 2).mean())),
            "acc_majority_class": float((held == mode).mean())}
