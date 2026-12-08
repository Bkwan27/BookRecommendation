"""EASE (Steck, WWW 2019) as a fourth frozen expert. Adapted from Bryan's moe/score_ease.py (#8).

    python -m moe.ease --out runs/ease        # select lam + X on expert_select users, test once

Closed-form item-item model: B = argmin ||X - XB||^2 + lam ||B||^2 with diag(B) = 0, solved as
P = (X^T X + lam I)^-1, B = -P / diag(P), diag(B) = 0; scores = X B.
X is built from TRAIN only: "pos" (positive train ratings) or "all" (every train rating, binary).
lam and the X variant are chosen on val Recall@20 of the expert_select users only (README invariants
11, 13). There is no checkpoint: B is recomputed from results.json (about a minute on CPU), so the run
directory holds only results.json, which moe.experts checks like any other expert.

Differences from #8: X^T X is computed sparsely (the dense [U x I] X is never built), and the output
is a run directory for moe.experts rather than a precomputed score matrix.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from common.metrics import ranking_metrics
from common.process import load_processed
from common.val_split import load_val_roles


def design_matrix(data: dict, variant: str) -> sp.csr_matrix:
    if variant == "pos":
        X = data["train"]
    elif variant == "all":
        X = (data["seen_before_val"] > 0)
    else:
        raise ValueError(variant)
    return sp.csr_matrix(X, dtype=np.float32)


def ease_B(X: sp.csr_matrix, lam: float) -> torch.Tensor:
    """Item-item weights [I, I] (float32)."""
    G = torch.as_tensor((X.T @ X).toarray(), dtype=torch.float64)
    G.diagonal().add_(lam)
    P = torch.linalg.inv(G)
    B = -P / P.diagonal()[None, :]
    B.diagonal().zero_()
    return B.float()


class EASEExpert:
    name = "ease"
    has_rating_head = False

    def __init__(self, X: sp.csr_matrix, B: torch.Tensor, device="cpu"):
        self.X, self.B = X, B.to(device)

    @torch.no_grad()
    def score_all(self, users: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(self.X[np.asarray(users)].toarray(), device=self.B.device)
        return x @ self.B

    def rating_logits(self, users, items):
        return None

    @classmethod
    def from_run(cls, run_dir, data: dict, data_dir=None, device="cpu"):
        from .experts import _check_run
        res = _check_run(Path(run_dir), data)
        X = design_matrix(data, res["variant"])
        return cls(X, ease_B(X, res["lam"]), device)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--out", default="runs/ease")
    p.add_argument("--lams", type=float, nargs="+", default=[300, 1000, 3000, 10000])
    p.add_argument("--variants", nargs="+", default=["pos", "all"])
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    t0 = time.time()
    data = load_processed(a.processed_dir)
    select = load_val_roles(data)["expert_select"]
    sweep, best = [], None
    for var in a.variants:
        X = design_matrix(data, var)
        for lam in a.lams:
            e = EASEExpert(X, ease_B(X, lam))
            m = ranking_metrics(e.score_all, data["val"], data["seen_before_val"], users=select, batch_size=1024)
            sweep.append({"variant": var, "lam": lam, "recall@20": m["recall@20"], "ndcg@20": m["ndcg@20"]})
            print(f"[{time.time() - t0:5.0f}s] X={var} lam={lam:g} expert_select R@20={m['recall@20']:.4f}", flush=True)
            if best is None or m["recall@20"] > best[0]:
                best = (m["recall@20"], var, lam, m)
    _, var, lam, sel = best
    X = design_matrix(data, var)
    e = EASEExpert(X, ease_B(X, lam))
    test = ranking_metrics(e.score_all, data["test"], data["seen_before_test"], batch_size=1024)   # once
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({
        "model": "ease", "fingerprint": data["fingerprint"], "select_role": "expert_select",
        "n_select_users": int(len(select)), "variant": var, "lam": lam, "sweep": sweep,
        "val_select": sel, "test": test, "adapted_from": "moe/score_ease.py (#8, Bryan)",
        "args": {**vars(a)}}, indent=2))
    print(f"best X={var} lam={lam:g} | expert_select R@20 {sel['recall@20']:.4f} | "
          f"test R@20 {test['recall@20']:.4f} N@20 {test['ndcg@20']:.4f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
