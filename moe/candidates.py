"""Router training data: per VALIDATION user, a fixed candidate list scored by every frozen expert.

For a user u (router_fit / router_tune role):
    candidates = u's val ratings (all stars; labels 1..5)
               + random unrated books + hard negatives (label 0)
    negatives exclude everything u rated in train OR val
Each expert's scores are standardised per user over the WHOLE unmasked catalogue (mask = books
rated in train), exactly as at evaluation time, and then gathered at the candidates. Experts with
a rating head also give log P(stars) for every candidate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from common.expert import standardize_per_user
from common.metrics import mask_scores
from common.negatives import PairSet, sample_negatives


@dataclass
class RouterData:
    users: np.ndarray        # [N]
    items: torch.Tensor      # [N, C] long, -1 = padding
    label: torch.Tensor      # [N, C] long: 0 sampled negative, 1..5 val rating
    valid: torch.Tensor      # [N, C] bool
    z: torch.Tensor          # [N, C, E] standardised expert scores
    lp: torch.Tensor         # [N, C, E, 5] log P(stars) (zeros for experts without a head)
    has_head: torch.Tensor   # [E] bool
    avail: torch.Tensor      # [N, E] bool

    def __len__(self):
        return len(self.users)

    def slice(self, idx) -> "RouterData":
        idx_t = torch.as_tensor(idx)
        return RouterData(self.users[idx], self.items[idx_t], self.label[idx_t], self.valid[idx_t],
                          self.z[idx_t], self.lp[idx_t], self.has_head, self.avail[idx_t])


def _group(rows: dict, n_users: int):
    order = np.lexsort((rows["t"], rows["user"]))
    u, i, r = rows["user"][order], rows["item"][order], rows["rating"][order]
    ptr = np.concatenate([[0], np.cumsum(np.bincount(u, minlength=n_users))])
    return ptr, i, r


@torch.no_grad()
def expert_z_all(experts, users: np.ndarray, exclude_rows) -> torch.Tensor:
    """[B, I, E] standardised scores over the unmasked catalogue; masked books stay -inf."""
    zs = []
    for e in experts:
        s = mask_scores(e.score_all(users).float().cpu(), exclude_rows)
        zs.append(standardize_per_user(s))
    return torch.stack(zs, -1)


@torch.no_grad()
def build_router_data(experts, data: dict, users: np.ndarray, *, nbrs: np.ndarray | None,
                      n_random: int = 64, n_hard: int = 32, hard_rank=(10, 100), seed: int = 0,
                      batch_users: int = 256) -> RouterData:
    rng = np.random.default_rng(seed)
    n_u, n_i = data["n_users"], data["n_items"]
    users = np.asarray(users)
    vptr, vitem, vrat = _group(data["val_rows"], n_u)
    tptr, titem, _ = _group(data["train_all"], n_u)
    known = PairSet(np.concatenate([data["train_all"]["user"], data["val_rows"]["user"]]),
                    np.concatenate([data["train_all"]["item"], data["val_rows"]["item"]]), n_i)
    n_val = vptr[users + 1] - vptr[users]
    V = int(n_val.max()) if len(users) else 1
    C = V + n_random + (n_hard if nbrs is not None else 0)
    E = len(experts)
    has_head = torch.tensor([bool(e.has_rating_head) for e in experts])
    out = {k: [] for k in ("items", "label", "valid", "z", "lp")}
    for s in range(0, len(users), batch_users):
        b = users[s:s + batch_users]
        B = len(b)
        items = np.full((B, C), -1, np.int64)
        label = np.zeros((B, C), np.int64)
        valid = np.zeros((B, C), bool)
        for j, u in enumerate(b):
            a, c = vptr[u], vptr[u + 1]
            items[j, :c - a], label[j, :c - a], valid[j, :c - a] = vitem[a:c], vrat[a:c], True
        anchors = [titem[tptr[u]:tptr[u + 1]] for u in b]
        neg, nvalid, _ = sample_negatives(b, anchors, known, n_i, rng, n_random,
                                          n_hard if nbrs is not None else 0, nbrs, hard_rank)
        items[:, V:V + neg.shape[1]], valid[:, V:V + neg.shape[1]] = neg, nvalid
        it = torch.as_tensor(items)
        zfull = expert_z_all(experts, b, data["seen_before_val"][b])         # [B, I, E]
        z = torch.gather(zfull, 1, it.clamp(min=0)[..., None].expand(-1, -1, E))
        assert torch.isfinite(z[torch.as_tensor(valid)]).all(), "a candidate was masked"
        z = torch.where(torch.as_tensor(valid)[..., None], z, torch.zeros_like(z))
        lp = torch.zeros(B, C, E, 5)
        for k, e in enumerate(experts):
            if e.has_rating_head:
                lp[:, :, k] = e.rating_logits(b, it).float().cpu().log_softmax(-1)
        for key, v in (("items", it), ("label", torch.as_tensor(label)), ("valid", torch.as_tensor(valid)),
                       ("z", z), ("lp", lp)):
            out[key].append(v)
    cat = {k: torch.cat(v) for k, v in out.items()}
    return RouterData(users, cat["items"], cat["label"], cat["valid"], cat["z"], cat["lp"], has_head,
                      torch.ones(len(users), E, dtype=torch.bool))
