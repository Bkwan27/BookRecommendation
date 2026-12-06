"""RP3beta (Paudel et al. 2017) as an extra frozen expert for the MoE router.

    python -m moe.score_rp3beta --processed-dir data/processed --out runs/moe_scores

A 3-step random walk user -> book -> user -> book on the train graph, with transition probabilities
raised to alpha and the target book's popularity divided out as pop^beta:
    P_ui = row-normalised X,  P_iu = row-normalised X^T,  W = (P_iu^alpha @ P_ui^alpha) * pop^-beta,
    diag(W) = 0, keep each row's top-k, scores = X W.
X is built from TRAIN only ("pos": positive train interactions, "all": every train rating, binary).
The variant, alpha, beta and top-k are chosen on val Recall@20 of the ``expert_select`` users only
(published val roles, common/val_split.py; the router's users are never touched), then the full
[U x I] score matrix is written to <out>/rp3beta.npy like the other experts.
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


def _row_normalise(M: sp.csr_matrix) -> sp.csr_matrix:
    d = np.asarray(M.sum(1)).ravel()
    return (sp.diags(1.0 / np.maximum(d, 1e-12)) @ M).tocsr()


def rp3beta_W(X: sp.csr_matrix, alpha: float, beta: float, device) -> torch.Tensor:
    """Dense [I, I] RP3beta similarity before top-k pruning (diagonal zeroed)."""
    X = X.tocsr().astype(np.float32)
    Pui = _row_normalise(X)
    Piu = _row_normalise(X.T.tocsr())
    Pui.data **= alpha
    Piu.data **= alpha
    Piu = Piu.tocoo()
    idx = torch.from_numpy(np.vstack([Piu.row, Piu.col]).astype(np.int64))
    A = torch.sparse_coo_tensor(idx, torch.from_numpy(Piu.data), Piu.shape, device=device,
                                check_invariants=False)
    W = torch.sparse.mm(A, torch.as_tensor(Pui.toarray(), device=device))
    pop = torch.as_tensor(np.asarray(X.sum(0)).ravel(), device=device).clamp_min(1.0)
    W *= pop.pow(-beta)[None, :]
    W.fill_diagonal_(0.0)
    return W


def prune_topk(W: torch.Tensor, k: int) -> torch.Tensor:
    """Keep each row's k largest entries (k <= 0 or k >= I keeps everything)."""
    if k <= 0 or k >= W.shape[1]:
        return W
    out = torch.zeros_like(W)
    v, i = torch.topk(W, k, dim=1)
    return out.scatter_(1, i, v)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED))
    p.add_argument("--out", default="runs/moe_scores")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    p.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6])
    p.add_argument("--topks", type=int, nargs="+", default=[100, 200, 500, 0], help="0 = no pruning")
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
        for alpha in args.alphas:
            for beta in args.betas:
                W_full = rp3beta_W(X, alpha, beta, device)
                for k in args.topks:
                    W = prune_topk(W_full, k)
                    fn = lambda users, X=X, W=W: torch.as_tensor(X[users].toarray(), device=device) @ W
                    m = ranking_metrics(fn, data["val"], data["seen_before_val"], users=tune,
                                        batch_size=1024, ks=(20,))
                    sweep.append({"variant": var, "alpha": alpha, "beta": beta, "topk": k,
                                  "recall@20": m["recall@20"], "ndcg@20": m["ndcg@20"]})
                    print(f"[{time.time() - t0:5.0f}s] X={var} alpha={alpha:g} beta={beta:g} topk={k} "
                          f"val R@20={m['recall@20']:.4f} N@20={m['ndcg@20']:.4f}", flush=True)
                    if best is None or m["recall@20"] > best[0]:
                        best = (m["recall@20"], var, alpha, beta, k)
                    del W
                del W_full
    _, var, alpha, beta, k = best
    print(f"best: X={var} alpha={alpha:g} beta={beta:g} topk={k}", flush=True)

    X = Xs[var].tocsr()
    W = prune_topk(rp3beta_W(X, alpha, beta, device), k)
    fn = lambda users: torch.as_tensor(X[users].toarray(), device=device) @ W
    val = ranking_metrics(fn, data["val"], data["seen_before_val"], batch_size=1024)
    test = ranking_metrics(fn, data["test"], data["seen_before_test"], batch_size=1024)
    print(f"RP3beta full val R@20={val['recall@20']:.4f} | test R@20={test['recall@20']:.4f} "
          f"N@20={test['ndcg@20']:.4f}", flush=True)

    S = np.lib.format.open_memmap(out / "rp3beta.npy", mode="w+", dtype=np.float32, shape=(U, I))
    for s in range(0, U, 4096):
        users = np.arange(s, min(s + 4096, U))
        S[s:s + len(users)] = fn(users).cpu().numpy()
    S.flush()
    assert np.isfinite(S).all()
    del S
    meta = json.loads(meta_path.read_text())   # re-read: another scorer may have written meanwhile
    meta["rp3beta"] = {"run_dir": None, "select_role": "expert_select", "variant": var, "alpha": alpha,
                       "beta": beta, "topk": k, "seconds": round(time.time() - t0, 1),
                       "sweep": sweep, "val": val, "test": test}
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"wrote {out / 'rp3beta.npy'} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
