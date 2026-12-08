"""Shared negative sampling (README invariant 7). Everything is built from TRAIN data only.

  * PairSet            fast "has user u rated / is u known to know book i?" lookups
  * corated_neighbors  top-k books by cosine co-rating similarity (book-book graph)
  * sample_negatives   per user: uniform unrated books + PinSAGE-style HARD negatives, i.e. books
                       ranked hard_rank[0]..hard_rank[1] among the co-rated neighbours of one of
                       the user's train books: close to the user in the graph, but not connected.
The user's own 1-2 star books are the third kind of negative; they come in through the labels
of common.losses.shared_objective, not from here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp


class PairSet:
    """Vectorised membership test for (user, item) pairs."""

    def __init__(self, user, item, n_items):
        self.n_items = n_items
        self.keys = np.unique(np.asarray(user, np.int64) * n_items + np.asarray(item, np.int64))

    def contains(self, user, item) -> np.ndarray:
        k = np.asarray(user, dtype=np.int64) * self.n_items + np.asarray(item, dtype=np.int64)
        if len(self.keys) == 0:
            return np.zeros(k.shape, dtype=bool)
        idx = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
        return self.keys[idx] == k

    @classmethod
    def from_csr(cls, m: sp.csr_matrix) -> "PairSet":
        c = m.tocoo()
        return cls(c.row, c.col, m.shape[1])


def corated_neighbors(edges, n_items: int, k: int = 200, chunk: int = 1000,
                      cache: Path | str | None = None, n_users: int | None = None) -> np.ndarray:
    """Top-``k`` books by cosine co-rating similarity, from train edges only. [n_items, k].

    ``edges``: a {"user", "item"} dict of train rows (e.g. load_processed()["train_all"]), a
    [users x items] CSR, or any per-user history with ``indptr``/``book``/``n_users`` (graph
    transformer's UserHistory).
    """
    if cache is not None and Path(cache).exists():
        nb = np.load(cache)["nbrs"]
        if nb.shape == (n_items, k):
            return nb
    if sp.issparse(edges):
        R = sp.csr_matrix(edges, dtype=np.float32, copy=True)   # never modify the caller's matrix
        R.data[:] = 1.0
    else:
        if isinstance(edges, dict):
            users, items = np.asarray(edges["user"]), np.asarray(edges["item"])
            n_u = n_users or int(users.max()) + 1
        else:
            n_u = edges.n_users
            users, items = np.repeat(np.arange(n_u), np.diff(edges.indptr)), edges.book
        R = sp.csr_matrix((np.ones(len(users), np.float32), (users, items)), shape=(n_u, n_items))
        R.data[:] = 1.0     # duplicates (if any) count once
    deg = np.asarray(R.sum(0)).ravel()
    inv = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    Rt = R.T.tocsr()
    R = R.tocsc()
    out = np.empty((n_items, k), dtype=np.int32)
    for a in range(0, n_items, chunk):
        b = min(a + chunk, n_items)
        C = (Rt @ R[:, a:b]).toarray()                     # [n_items, b-a] co-counts
        C *= inv[:, None]
        C *= inv[None, a:b]
        C[np.arange(a, b), np.arange(b - a)] = -1.0          # drop self
        top = np.argpartition(-C, k, axis=0)[:k]              # [k, b-a] unordered
        vals = np.take_along_axis(C, top, axis=0)
        order = np.argsort(-vals, axis=0)
        out[a:b] = np.take_along_axis(top, order, axis=0).T
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, nbrs=out)
    return out


def sample_negatives(users: np.ndarray, anchors: list[np.ndarray], known: PairSet, n_items: int,
                     rng: np.random.Generator, n_random: int, n_hard: int = 0,
                     nbrs: np.ndarray | None = None, hard_rank: tuple[int, int] = (10, 100)):
    """Negatives for each user: [B, n_random + n_hard] items, a validity mask, and an is-hard mask.

    anchors[i]  the user's TRAIN books (hard negatives are neighbours of a random anchor)
    known       pairs that must not be negatives (train ratings; the router adds val ratings)
    A sampled item that is known is masked out rather than resampled (cheap, unbiased enough at
    ~1% density).
    """
    B = len(users)
    neg = rng.integers(0, n_items, (B, n_random))
    hard = np.zeros((B, n_random), bool)
    if n_hard and nbrs is not None:
        lo, hi = hard_rank
        assert hi <= nbrs.shape[1]
        anc = np.stack([rng.choice(a, n_hard) if len(a) else rng.integers(0, n_items, n_hard)
                        for a in anchors])
        ranks = rng.integers(lo, hi, (B, n_hard))
        neg = np.concatenate([neg, nbrs[anc, ranks]], 1)
        hard = np.concatenate([hard, np.ones((B, n_hard), bool)], 1)
    U = np.repeat(np.asarray(users)[:, None], neg.shape[1], 1)
    valid = ~known.contains(U, neg)
    return neg.astype(np.int64), valid, hard
