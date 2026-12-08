"""Train the MoE router on frozen experts (README "MoE pipeline").

    python -m moe.train_router \
        --lightgcn runs/lgcn_L3_d64_bs65k_lr5e-3 --pinsage runs/pinsage --graph-transformer runs/gt_full

1. load the experts from their run dirs (all must report the same split fingerprint)
2. router_fit users (common/val_split.py): candidate lists from their val ratings + negatives,
   scored by every expert (standardised per user over the unmasked catalogue)
3. train the router with the shared objective + load balancing + expert dropout; select the epoch
   on full-ranking val Recall@20 of router_tune users (never the experts' expert_select users)
4. the same for a counts-only router (baseline)
5. evaluate every method once on all test users -> runs/moe/results.json
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from common.losses import LossConfig, shared_objective
from common.metrics import users_with_targets
from common.negatives import corated_neighbors
from common.process import load_item_features, load_processed
from common.val_split import load_val_roles
from .candidates import RouterData, build_router_data, expert_z_all
from .evaluate import evaluate_methods
from .experts import load_experts
from .features import FeatureBuilder
from .router import Router, expert_dropout, load_balance, mix_scores, mix_star_logprob

VAL_ROLES_SEED = 0


def train_router(router: Router, fb: FeatureBuilder, fit: RouterData, tune_eval, *, epochs: int = 30,
                 batch_users: int = 512, lr: float = 1e-3, balance: float = 0.01, p_drop: float = 0.1,
                 patience: int = 5, loss_cfg: LossConfig = LossConfig(), seed: int = 0, log=print):
    """tune_eval(router) -> val Recall@20 on tune users. Returns the best router state and history."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(router.parameters(), lr=lr)
    best, best_state, history, bad = -1.0, None, [], 0
    for epoch in range(1, epochs + 1):
        router.train()
        perm = torch.randperm(len(fit), generator=g).numpy()
        tot, n = {}, 0
        for s in range(0, len(fit), batch_users):
            d = fit.slice(perm[s:s + batch_users])
            avail = expert_dropout(d.avail, p_drop, g)
            phi = fb.build(d.users, d.items, d.z, avail)
            gates = router(phi, avail)
            score = mix_scores(gates, d.z, avail)
            lp, star_ok = mix_star_logprob(gates, d.lp, d.has_head)
            loss, parts = shared_objective(score, d.label, d.valid, lp, loss_cfg, star_valid=star_ok)
            l_bal = load_balance(gates, d.valid)
            total = loss + balance * l_bal
            opt.zero_grad(); total.backward(); opt.step()
            parts["balance"] = l_bal.item()
            for k, v in parts.items():
                tot[k] = tot.get(k, 0.0) + v
            n += 1
        tune = tune_eval(router)
        rec = {"epoch": epoch, **{k: v / n for k, v in tot.items()}, "tune_recall@20": tune}
        history.append(rec)
        log(json.dumps(rec))
        if tune > best:
            best, bad = tune, 0
            best_state = {k: v.detach().clone() for k, v in router.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    router.load_state_dict(best_state)
    return best, history


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = p.add_argument
    a("--lightgcn", help="LightGCN run dir"); a("--pinsage", help="PinSAGE run dir")
    a("--graph-transformer", help="graph-transformer run dir"); a("--ease", help="EASE run dir (moe.ease)")
    a("--processed-dir", default="data/processed")
    a("--n-random", type=int, default=64); a("--n-hard", type=int, default=32)
    a("--hard-rank", type=int, nargs=2, default=[10, 100])
    a("--epochs", type=int, default=30); a("--batch-users", type=int, default=512)
    a("--lr", type=float, default=1e-3); a("--hidden", type=int, default=64)
    a("--balance", type=float, default=0.01, help="load-balancing weight")
    a("--expert-dropout", type=float, default=0.1)
    a("--patience", type=int, default=5)
    a("--tune-users", type=int, default=3000, help="cap on router_tune users for per-epoch eval (0 = all)")
    a("--fit-users", type=int, default=0, help="cap on router_fit users (0 = all)")
    a("--test-users", type=int, default=0, help="cap on test users (0 = all)")
    a("--eval-batch", type=int, default=128)
    a("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="device for the experts")
    a("--seed", type=int, default=0)
    a("--out", default="runs/moe")
    a("--eval-tune-all", action="store_true",
      help="after test, also evaluate every method on ALL router_tune users (analysis only, nothing is "
           "selected on it) and write <out>/val_router_tune.json")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    runs = {k: v for k, v in (("lightgcn", args.lightgcn), ("pinsage", args.pinsage),
                              ("graph_transformer", args.graph_transformer), ("ease", args.ease)) if v}
    if not runs:
        raise SystemExit("pass at least one expert run dir (--lightgcn / --pinsage / --graph-transformer)")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    data, feats = load_processed(args.processed_dir), load_item_features(args.processed_dir)
    # seed 0 is the published split every expert was selected with; no flag, so it cannot drift
    roles = load_val_roles(data, VAL_ROLES_SEED)
    experts = load_experts(runs, data, args.processed_dir, args.device)
    print(f"experts {[e.name for e in experts]} on fingerprint {data['fingerprint']} ({time.time() - t0:.0f}s)")
    nbrs = corated_neighbors(data["train_all"], data["n_items"], k=args.hard_rank[1], n_users=data["n_users"],
                             cache=Path(args.processed_dir) / "cache" / f"corated_{data['fingerprint']}_k{args.hard_rank[1]}.npz")

    def cap(u, n):
        return u if not n or n >= len(u) else np.sort(rng.choice(u, n, replace=False))

    fit_users, tune_users = cap(roles["router_fit"], args.fit_users), cap(roles["router_tune"], args.tune_users)
    t = time.time()
    fit = build_router_data(experts, data, fit_users, nbrs=nbrs, n_random=args.n_random, n_hard=args.n_hard,
                            hard_rank=tuple(args.hard_rank), seed=args.seed)
    print(f"router_fit candidates: {len(fit)} users x {fit.items.shape[1]} ({time.time() - t:.0f}s)")

    # expert scores for tune users, computed once and reused every epoch. float32 (as at test
    # time): float16 steps (~0.003 near the top) create ties that can change the tune epoch.
    tune_users = users_with_targets(data["val"], tune_users)
    z_cache = {}
    for s in range(0, len(tune_users), args.eval_batch):
        b = tune_users[s:s + args.eval_batch]
        z_cache[s] = (b, expert_z_all(experts, b, data["seen_before_val"][b]))

    def tune_eval_for(name, fb):
        def f(router):
            r = evaluate_methods(experts, {name: (router, fb)}, data, "val", tune_users,
                                 batch_users=args.eval_batch, z_cache=z_cache)
            return r["methods"][name]["recall@20"]
        return f

    trained, results = {}, {}
    for name, feature_set in (("moe", "full"), ("router_counts", "counts")):
        fb = FeatureBuilder(data, feats, len(experts), feature_set)
        router = Router(fb.n_features, len(experts), hidden=args.hidden)
        best, hist = train_router(router, fb, fit, tune_eval_for(name, fb), epochs=args.epochs,
                                  batch_users=args.batch_users, lr=args.lr, balance=args.balance,
                                  p_drop=args.expert_dropout, patience=args.patience, seed=args.seed,
                                  log=lambda s, n=name: print(f"[{n}] {s}", flush=True))
        trained[name] = (router, fb)
        results[name] = {"best_tune_recall@20": best, "history": hist}

    test_users = cap(users_with_targets(data["test"]), args.test_users)   # exactly N evaluated users
    test = evaluate_methods(experts, trained, data, "test", test_users, batch_users=args.eval_batch)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (router, _) in trained.items():
        torch.save(router.state_dict(), out / f"{name}.pt")
    summary = {"model": "moe", "fingerprint": data["fingerprint"], "experts": runs, "args": vars(args),
               "loss_config": asdict(LossConfig()), "val_roles_seed": VAL_ROLES_SEED,
               "n_fit_users": int(len(fit_users)), "n_tune_users": int(len(tune_users)),
               "routers": results, "test": test}
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    for m, r in test["methods"].items():
        print(f"test {m:28s} R@20={r['recall@20']:.4f} N@20={r['ndcg@20']:.4f}")
    print(f"test oracle (best expert per user) R@20={test['oracle_best_expert_per_user']['recall@20']:.4f}")
    print(f"wrote {out / 'results.json'}")
    if args.eval_tune_all:
        # Analysis only: the routers already chose their epochs on `tune_users` (a capped subset).
        all_tune = users_with_targets(data["val"], roles["router_tune"])
        val = evaluate_methods(experts, trained, data, "val", all_tune, batch_users=args.eval_batch)
        note = (f"moe.evaluate.evaluate_methods on all {len(all_tune):,} router_tune users, split 'val', with "
                f"the routers trained by this run. Analysis only: nothing was selected on it. The routers "
                f"chose their epochs on a {len(tune_users):,}-user subset of these users.")
        (out / "val_router_tune.json").write_text(json.dumps(
            {"note": note, "split": "val", "users": "router_tune (all)", **val}, indent=2))
        for m, r in val["methods"].items():
            print(f"val (all router_tune) {m:28s} R@20={r['recall@20']:.4f}")
        print(f"wrote {out / 'val_router_tune.json'}")


if __name__ == "__main__":
    main()
