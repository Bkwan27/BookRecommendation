"""Precompute every frozen expert's full score matrix [U x I] (train history only) for the router.

    python -m moe.score_experts --lightgcn runs/lgcn_L3_d64 --pinsage runs/pinsage_sweep/lr3e-4 \
        --graph-transformer runs/gt_d64_L2 --processed-dir data/processed --out runs/moe_scores

Writes <out>/<expert>.npy (float32 [n_users, n_items]) plus, for the graph transformer (the only
expert with a rating head), expected stars / argmax stars on every val and test held-out rating.
<out>/meta.json records each expert's run dir, split fingerprint and ``select_role``;
moe.train_score_router refuses experts whose entry doesn't say ``select_role == "expert_select"``
(moe.experts already refuses such runs here, at load time).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common.process import DEFAULT_PROCESSED, load_processed
from .experts import ADAPTERS


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED))
    p.add_argument("--lightgcn")
    p.add_argument("--pinsage")
    p.add_argument("--graph-transformer")
    p.add_argument("--out", default="runs/moe_scores")
    p.add_argument("--batch-users", type=int, default=0, help="0 = per-expert default")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = load_processed(args.processed_dir)
    U, I = data["n_users"], data["n_items"]
    runs = {"lightgcn": args.lightgcn, "pinsage": args.pinsage, "graph_transformer": args.graph_transformer}
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta.get("fingerprint", data["fingerprint"]) != data["fingerprint"]:
        raise ValueError(f"{out} holds scores for split {meta['fingerprint']}, not {data['fingerprint']}; "
                         "use a fresh --out")
    meta["fingerprint"] = data["fingerprint"]

    for name, run_dir in runs.items():
        if not run_dir:
            continue
        t0 = time.time()
        expert = ADAPTERS[name].from_run(run_dir, data, args.processed_dir, args.device)
        bs = args.batch_users or (64 if name == "graph_transformer" else 2048)
        S = np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=np.float32, shape=(U, I))
        for s in range(0, U, bs):
            users = np.arange(s, min(s + bs, U))
            S[s:s + len(users)] = expert.score_all(users).float().cpu().numpy()
            if (s // bs) % 50 == 0:
                print(f"{name}: {s + len(users):,}/{U:,} users ({time.time() - t0:.0f}s)", flush=True)
        S.flush()
        assert np.isfinite(S).all(), f"{name} produced non-finite scores"
        del S

        if name == "graph_transformer":   # star predictions on all held-out ratings
            for split in ("val", "test"):
                rows = data[f"{split}_rows"]
                order = np.argsort(rows["user"], kind="stable")
                u_s, i_s = rows["user"][order], rows["item"][order]
                bounds = np.r_[0, np.flatnonzero(np.diff(u_s)) + 1, len(u_s)]
                exp_r = np.empty(len(u_s), np.float32)
                cls = np.empty(len(u_s), np.int64)
                for a in range(0, len(bounds) - 1, bs):
                    seg = bounds[a:a + bs + 1]
                    users = u_s[seg[:-1]]
                    items = [i_s[x:y] for x, y in zip(seg[:-1], seg[1:])]
                    H = max(len(x) for x in items)
                    pad = np.full((len(items), H), I, np.int64)   # I = the model's padding row
                    for k, x in enumerate(items):
                        pad[k, :len(x)] = x
                    logits = expert.rating_logits(users, torch.as_tensor(pad)).float()
                    probs = logits.softmax(-1)
                    e = (probs * torch.arange(1, 6, device=probs.device)).sum(-1).cpu().numpy()
                    c = (logits.argmax(-1) + 1).cpu().numpy()
                    for k, (x, y) in enumerate(zip(seg[:-1], seg[1:])):
                        exp_r[x:y], cls[x:y] = e[k, :y - x], c[k, :y - x]
                inv = np.empty_like(order)
                inv[order] = np.arange(len(order))
                np.savez(out / f"gt_stars_{split}.npz", expected=exp_r[inv], argmax=cls[inv])
        res = json.loads((Path(run_dir) / "results.json").read_text())   # from_run checked it
        meta[name] = {"run_dir": run_dir, "fingerprint": res["fingerprint"],
                      "select_role": res["select_role"], "seconds": round(time.time() - t0, 1)}
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"{name}: done in {time.time() - t0:.0f}s", flush=True)
        del expert
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
