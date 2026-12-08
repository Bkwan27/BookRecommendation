"""Router input features phi(u, v), computed from TRAIN data only (README invariant 3).

per user  log #train ratings, mean / std of train stars, genre entropy of the user's train books
per book  log #train positives, publication-year bucket (ordinal; unknown years get the mean of the
          known ones) and an is-unknown-year flag
per pair  each expert's per-user-standardised score z_i, the spread of z across experts
          (disagreement), and an availability flag per expert

feature_set="counts" keeps only log #ratings (user), log #positives (book) and the availability
flags: the "router that only sees rating counts" baseline.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

USER_COLS = ("user_log_n", "user_mean", "user_std", "user_genre_entropy")
BOOK_COLS = ("book_log_pos", "book_year", "book_year_unknown")


def _zscore(x: np.ndarray) -> np.ndarray:
    return ((x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1.0)).astype(np.float32)


class FeatureBuilder:
    def __init__(self, data: dict, feats: dict, n_experts: int, feature_set: str = "full"):
        assert feature_set in ("full", "counts")
        self.n_experts, self.feature_set = n_experts, feature_set
        n_u, n_i = data["n_users"], data["n_items"]
        tr = data["train_all"]
        cnt = np.bincount(tr["user"], minlength=n_u).astype(np.float64)
        s1 = np.bincount(tr["user"], tr["rating"], minlength=n_u)
        s2 = np.bincount(tr["user"], tr["rating"].astype(np.float64) ** 2, minlength=n_u)
        mean = s1 / np.maximum(cnt, 1)
        std = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mean ** 2, 0))
        R = sp.csr_matrix((np.ones(len(tr["user"]), np.float32), (tr["user"], tr["item"])), shape=(n_u, n_i))
        genre = R @ feats["tags"]                                     # [U x tags] summed tag weights
        genre = sp.csr_matrix(genre)
        rowsum = np.asarray(genre.sum(1)).ravel()
        p = genre.multiply(1.0 / np.maximum(rowsum, 1e-12)[:, None]).tocsr()
        ent = -np.asarray(p.multiply(_safe_log(p)).sum(1)).ravel()   # Shannon entropy of genres
        users = np.stack([np.log1p(cnt), mean, std, ent], 1)
        pos = np.asarray(data["train"].sum(0)).ravel()
        # common.process orders the year vocabulary chronologically with "unknown" LAST, so its code
        # would otherwise read as the newest era; code 0 (<rare/unknown>) is unknown too.
        vocab = [str(v) for v in feats["vocab_year_bucket"]]
        code = feats["year_bucket"].astype(np.int64)
        unknown = code == 0
        if "unknown" in vocab:
            unknown |= code == vocab.index("unknown")
        year = code.astype(np.float64)
        year[~unknown] = (year[~unknown] - 1) / max(1, int(year[~unknown].max()) - 1)
        year[unknown] = year[~unknown].mean() if (~unknown).any() else 0.0
        books = np.stack([np.log1p(pos), year, unknown.astype(np.float64)], 1)
        self.user = torch.as_tensor(_zscore(users))
        self.book = torch.as_tensor(_zscore(books))
        if feature_set == "counts":
            self.user, self.book = self.user[:, :1], self.book[:, :1]

    @property
    def n_features(self) -> int:
        n = self.user.shape[1] + self.book.shape[1] + self.n_experts
        return n + (self.n_experts + 1 if self.feature_set == "full" else 0)

    def build(self, users: np.ndarray, items: torch.Tensor, z: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
        """users [B], items [B, C] (long, -1 = padding), z [B, C, E], avail [B, E] -> phi [B, C, F]."""
        dev = z.device
        B, C, E = z.shape
        uf = self.user.to(dev)[torch.as_tensor(users, device=dev)][:, None, :].expand(B, C, -1)
        bf = self.book.to(dev)[items.clamp(min=0)]
        av = avail[:, None, :].float().expand(B, C, E)
        parts = [uf, bf, av]
        if self.feature_set == "full":
            zm = torch.where(av > 0, z, torch.zeros_like(z))
            n_av = av.sum(-1, keepdim=True).clamp(min=1)
            mu = zm.sum(-1, keepdim=True) / n_av
            spread = (((zm - mu) * av) ** 2).sum(-1, keepdim=True).div(n_av).sqrt()
            parts += [zm, spread]
        return torch.cat(parts, -1)


def _safe_log(p: sp.csr_matrix) -> sp.csr_matrix:
    q = p.copy()
    q.data = np.log(np.maximum(q.data, 1e-12))
    return q
