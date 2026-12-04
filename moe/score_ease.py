"""EASE (Steck 2019) as an extra frozen expert for the MoE router.

    python -m moe.score_ease --processed-dir data/processed --out runs/moe_scores

Closed form item-item model: B = argmin ||X - XB||^2 + lam ||B||^2, diag(B) = 0, solved as
P = (X^T X + lam I)^-1, B = -P / diag(P), diag(B) = 0. Scores = X B.
X is built from TRAIN only ("pos": positive train interactions, "all": every train rating, binary).
lam and the X variant are chosen on val Recall@20 of the ``expert_select`` users only (published val
roles, common/val_split.py; the router's users are never touched), then the full [U x I] score matrix is written to <out>/ease.npy like the other experts.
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
from common.process import DEFAULT_PROCESSED, load_processed
from common.val_split import load_val_roles

VAL_ROLES_SEED = 0   # the published split every expert was selected with; no flag, so it cannot drift


def ease_B(X: sp.csr_matrix, lam: float, device) -> torch.Tensor:
    Xt = torch.as_tensor(X.toarray(), device=device)
    G = (Xt.T @ Xt).double()
    G.diagonal().add_(lam)
    P = torch.linalg.inv(G)
    B = -P / P.diagonal()[None, :]
    B.diagonal().zero_()
    return B.float()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED))
    p.add_argument("--out", default="runs/moe_scores")
    p.add_argument("--lams", type=float, nargs="+", default=[100, 300, 1000, 3000, 10000])
    p.add_argument("--variants", nargs="+", default=["pos", "all"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    device = torch.device(args.device)
    t0 = time.time()
    data = load_processed(args.processed_dir)
    U, I = data["n_users"], data["n_items"]
    out = Path(args.out)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text())
    if meta.get("fingerprint") != data["fingerprint"]:
        raise ValueError(f"{out} holds scores for split {meta.get('fingerprint')}, not {data['fingerprint']}")

    Xs = {"pos": data["train"].astype(np.float32),
          "all": (data["seen_before_val"] > 0).astype(np.float32)}
    tune = load_val_roles(data, VAL_ROLES_SEED)["expert_select"]

    sweep, best = [], None
    for var in args.variants:
        X = Xs[var].tocsr()
        for lam in args.lams:
            B = ease_B(X, lam, device)
            fn = lambda users, X=X, B=B: torch.as_tensor(X[users].toarray(), device=device) @ B
            m = ranking_metrics(fn, data["val"], data["seen_before_val"], users=tune, batch_size=1024, ks=(20,))
            sweep.append({"variant": var, "lam": lam, "recall@20": m["recall@20"], "ndcg@20": m["ndcg@20"]})
            print(f"[{time.time() - t0:5.0f}s] X={var} lam={lam:g} val R@20={m['recall@20']:.4f} "
                  f"N@20={m['ndcg@20']:.4f}", flush=True)
            if best is None or m["recall@20"] > best[0]:
                best = (m["recall@20"], var, lam)
            del B
    _, var, lam = best
    print(f"best: X={var} lam={lam:g}", flush=True)

    X = Xs[var].tocsr()
    B = ease_B(X, lam, device)
    fn = lambda users: torch.as_tensor(X[users].toarray(), device=device) @ B
    val = ranking_metrics(fn, data["val"], data["seen_before_val"], batch_size=1024)
    test = ranking_metrics(fn, data["test"], data["seen_before_test"], batch_size=1024)
    print(f"EASE full val R@20={val['recall@20']:.4f} | test R@20={test['recall@20']:.4f} "
          f"N@20={test['ndcg@20']:.4f}", flush=True)

    S = np.lib.format.open_memmap(out / "ease.npy", mode="w+", dtype=np.float32, shape=(U, I))
    for s in range(0, U, 4096):
        users = np.arange(s, min(s + 4096, U))
        S[s:s + len(users)] = fn(users).cpu().numpy()
    S.flush()
    assert np.isfinite(S).all()
    del S
    meta["ease"] = {"run_dir": None, "select_role": "expert_select", "variant": var, "lam": lam, "seconds": round(time.time() - t0, 1),
                    "sweep": sweep, "val": val, "test": test}
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"wrote {out / 'ease.npy'} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
