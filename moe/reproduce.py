"""Reproduce every committed result with the commands that produced it (the notebook's §13).

Each step re-runs one committed run into ``<out>/<run>/`` and reports its key numbers next to the
committed ``results.json``. The committed runs are never overwritten. The arguments below are the ones
each committed run recorded; ``tests/test_reproduce.py`` checks them against the committed files and
runs every step on the synthetic data.

    python -m moe.reproduce --out runs/repro                       # experts from the checkpoints-v1 release
    python -m moe.reproduce --out runs/repro --retrain-experts     # retrain the three experts first
    python -m moe.reproduce --out runs/repro --steps popularity ease score_matrices score_ease_pop_list

Steps, in order (``DEFAULT_STEPS``):
    popularity           runs/popularity                most-popular baseline
    ease                 runs/ease                      EASE, lambda and X chosen on expert_select
    moe_router           runs/moe                       moe.train_router: uniform, MoE, counts-only router
    intents              runs/intents                   moe.intents: intent modes and their baselines
    score_matrices       runs/moe_scores                score matrices of the three experts + EASE
    score_<config>       runs/moe_score_<config>        moe.train_score_router, one per config (#8)

Run from the repository root. From the released checkpoints all steps took 1 h 56 min on a Colab T4
(``moe_router`` 57 min; EASE 16 min, since it runs on the CPU, which is slow on Colab's two cores);
retraining the experts adds a few hours. ``comparison.json`` is rewritten after every step. On Colab
(2026-12-09) every deterministic step matched its committed run to within 1e-5. The learned routers'
GPU training isn't deterministic: the headline MoE got test Recall@20 0.0968 against 0.0979, with the
same selections. Retrained experts would differ more. ``moe_router``
and ``intents`` were run with the experts on CUDA and on CPU respectively; the device is not part of the
reproduced arguments.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent

# ------------------------------------------------------------------------- the three repository experts
RELEASE = "https://github.com/Bkwan27/BookRecommendation/releases/download/checkpoints-v1/"
# expert -> (committed run dir, release asset, checkpoint file in the run dir, SHA-256 from the release notes)
CHECKPOINTS = {
    "lightgcn": ("runs/lgcn_L3_d64", "lgcn_L3_d64-best.pt", "best.pt",
                 "7f4a0516e4cc297b98ddb8aab1c2c305e368d548bc9efcc8eaf129a2deadf95b"),
    "pinsage": ("runs/pinsage_sweep/lr3e-4", "pinsage_lr3e-4-model.pt", "model.pt",
                "1f85fedf8bb97e6299a0788e7498558e719b27f39ebe7c726ad025a67d9ce0a3"),
    "graph_transformer": ("runs/gt_d64_L2", "gt_d64_L2-best.pt", "best.pt",
                          "40962a6c9b220216651412239a29df2a62b40c9840e3506fdc5accf6c4f5274d"),
}
RETRAIN_DIRS = {"lightgcn": "lgcn_L3_d64", "pinsage": "pinsage_lr3e-4", "graph_transformer": "gt_d64_L2"}

# Tiny settings for the synthetic data (pipeline checks only; the numbers mean nothing).
TINY = {
    "lightgcn": ["--epochs", "2", "--dim", "8", "--layers", "2", "--batch_size", "256", "--eval_every", "1"],
    "pinsage": dict(epochs=1, pairs_per_epoch=256, batch_size=128, num_negatives=16, num_walks=5,
                    num_neighbors=3, dim=8),
    "graph_transformer": ["--epochs", "1", "--dim", "8", "--heads", "2", "--layers", "1", "--graph-nbrs", "5",
                          "--eval-users", "10", "--test-users", "10", "--batch-size", "16", "--hard-rank", "2", "10"],
    "ease": ["--lams", "10", "100"],
    "moe_router": ["--epochs", "2", "--n-random", "8", "--n-hard", "4", "--hard-rank", "2", "10",
                   "--batch-users", "16", "--eval-batch", "16"],
    "intents": ["--grid-step", "0.5", "--fit-users", "0", "--batch-users", "8"],
    "score_ease": ["--lams", "10", "100"],
    "score_router": ["--n-rand", "8", "--n-hard", "4", "--hard-pool", "20", "--epochs", "2", "--batch-size", "16",
                     "--grid-step", "0.5"],
}


def expert_argv(name: str, processed: str, out: str, device: str) -> list[str]:
    """Training arguments of the reported expert runs (each run's results.json records them)."""
    if name == "lightgcn":
        return ["--data_dir", processed, "--layers", "3", "--dim", "64", "--device", device,
                "--name", "lgcn_L3_d64", "--out", out]
    if name == "graph_transformer":
        return ["--processed-dir", processed, "--device", device, "--out", out]
    raise ValueError(name)


def pinsage_config(processed: str, out: str):
    """The reported PinSAGE run: lr 3e-4, val checked every 400k pairs (~1/8 epoch), up to 40 checks."""
    from pinsage.pinsage import Config
    return Config(data=processed, out=out, lr=3e-4, pairs_per_epoch=400_000, epochs=40, patience=6)


def train_experts(processed: str, out: Path, device: str, tiny: bool, log=print) -> dict[str, str]:
    """Retrain the three experts with the reported arguments; returns their run dirs."""
    from graphtransformer.train_graph_transformer import main as train_gt
    from lightgcn.train import main as train_lightgcn
    from pinsage.pinsage import main as train_pinsage
    dirs = {k: str(out / v) for k, v in RETRAIN_DIRS.items()}
    log("[repro] retraining LightGCN")
    train_lightgcn(expert_argv("lightgcn", processed, dirs["lightgcn"], device) + (TINY["lightgcn"] if tiny else []))
    log("[repro] retraining PinSAGE")
    cfg = pinsage_config(processed, dirs["pinsage"])
    train_pinsage(replace(cfg, **TINY["pinsage"]) if tiny else cfg)
    log("[repro] retraining the graph transformer")
    train_gt(expert_argv("graph_transformer", processed, dirs["graph_transformer"], device)
             + (TINY["graph_transformer"] if tiny else []))
    return dirs


def _download(asset: str, dest: Path, log=print) -> None:
    """Download to <dest>.part and rename, so an interrupted download never leaves a broken <dest>."""
    part = dest.with_name(dest.name + ".part")
    log(f"[repro] downloading {asset}")
    urllib.request.urlretrieve(RELEASE + asset, part)
    part.replace(dest)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_checkpoints(log=print) -> dict[str, str]:
    """Put the released checkpoints next to their committed results.json and check their SHA-256.
    A missing file is downloaded; a file with the wrong hash (stale or corrupted) is downloaded again once."""
    dirs = {}
    for name, (run_dir, asset, fname, sha) in CHECKPOINTS.items():
        dest = ROOT / run_dir / fname
        if not dest.exists():
            _download(asset, dest, log)
        if _sha256(dest) != sha:
            log(f"[repro] {dest} doesn't match the release's SHA-256; replacing it with the released file")
            _download(asset, dest, log)
            if _sha256(dest) != sha:
                raise ValueError(f"{dest}: SHA-256 {_sha256(dest)} != {sha} (release notes), even after a fresh download")
        dirs[name] = run_dir
    log("[repro] checkpoints in place and verified")
    return dirs


# ------------------------------------------------------------------------------------- analysis steps
E4 = ["--experts", "lightgcn", "pinsage", "graph_transformer", "ease", "--grid-step", "0.05"]
E5 = ["--experts", "lightgcn", "pinsage", "graph_transformer", "ease", "pop", "--grid-step", "0.1"]
SCORE_CONFIGS = {   # runs/moe_score_sweep.sh
    "3exp_list": ["--grid-step", "0.05", "--loss", "listwise", "--lr", "3e-4"],
    "ease_bpr": E4 + ["--lr", "3e-4"],
    "ease_list": E4 + ["--loss", "listwise", "--lr", "3e-4"],
    "ease_list_t05": E4 + ["--loss", "listwise", "--tau", "0.5", "--lr", "3e-4"],
    "ease_pop_list": E5 + ["--loss", "listwise", "--lr", "3e-4"],
}
DEFAULT_STEPS = (["popularity", "ease", "moe_router", "intents", "score_matrices"]
                 + [f"score_{c}" for c in SCORE_CONFIGS])
NEEDS_EXPERTS = {"moe_router", "intents", "score_matrices"}
COMMITTED_DIR = {"lightgcn": "runs/lgcn_L3_d64", "pinsage": "runs/pinsage_sweep/lr3e-4",
                 "graph_transformer": "runs/gt_d64_L2", "popularity": "runs/popularity", "ease": "runs/ease",
                 "moe_router": "runs/moe", "intents": "runs/intents", "score_matrices": "runs/moe_scores",
                 **{f"score_{c}": f"runs/moe_score_{c}" for c in SCORE_CONFIGS}}
OUT_DIR = {"popularity": "popularity", "ease": "ease", "moe_router": "moe", "intents": "intents",
           "score_matrices": "moe_scores", **{f"score_{c}": f"moe_score_{c}" for c in SCORE_CONFIGS}}


def step_argv(step: str, processed: str, experts: dict, out: Path, device: str, tiny: bool = False) -> list[str]:
    """Command-line arguments of one analysis step (for score_matrices: of moe.score_experts)."""
    E = ["--lightgcn", experts["lightgcn"], "--pinsage", experts["pinsage"],
         "--graph-transformer", experts["graph_transformer"]] if experts else []
    d = str(out / OUT_DIR[step])
    if step == "popularity":
        return ["--data_dir", processed, "--popularity", "--device", device, "--out", d]
    if step == "ease":
        return (["--processed-dir", processed, "--out", d, "--lams", "30", "100", "300", "1000", "3000", "10000",
                 "--variants", "pos", "all"] + (TINY["ease"] if tiny else []))
    if step == "moe_router":
        return (E + ["--processed-dir", processed, "--device", device, "--out", d, "--eval-tune-all"]
                + (TINY["moe_router"] if tiny else []))
    if step == "intents":
        return (E + ["--processed-dir", processed, "--fit-users", "4000", "--device", device, "--out", d]
                + (TINY["intents"] if tiny else []))
    if step == "score_matrices":
        return E + ["--processed-dir", processed, "--out", d]
    if step.startswith("score_"):
        return (["--processed-dir", processed, "--scores", str(out / OUT_DIR["score_matrices"]),
                 "--n-rand", "100", "--n-hard", "10", "--init", "grid"] + SCORE_CONFIGS[step[len("score_"):]]
                + ["--out", d] + (TINY["score_router"] if tiny else []))
    raise ValueError(step)


def run_step(step: str, processed: str, experts: dict, out: Path, device: str, tiny: bool) -> Path:
    """Run one analysis step in-process; returns its run dir."""
    argv = step_argv(step, processed, experts, out, device, tiny)
    if step == "popularity":
        from lightgcn.train import main
        main(argv)
    elif step == "ease":
        from moe.ease import main
        main(argv)
    elif step == "moe_router":
        from moe.train_router import main
        main(argv)
    elif step == "intents":
        from moe.intents import main
        main(argv)
    elif step == "score_matrices":
        from moe.score_ease import main as score_ease
        from moe.score_experts import main as score_experts
        score_experts(argv)
        score_ease(["--processed-dir", processed, "--out", str(out / OUT_DIR[step])]
                   + (TINY["score_ease"] if tiny else []))
    else:
        if not (out / OUT_DIR["score_matrices"] / "meta.json").exists():
            raise FileNotFoundError(f"{step} needs the score matrices: run the score_matrices step first")
        (out / OUT_DIR[step] / "log.txt").unlink(missing_ok=True)       # train_score_router appends
        from moe.train_score_router import main
        main(argv)
    return out / OUT_DIR[step]


# ----------------------------------------------------------------------------------------- comparison
# step -> [(label, file in the run dir, key path)]
_SCORE_CHECKS = [("selected method", "results.json", ("test", "selected", "method")),
                 ("test R@20, selected method", "results.json", ("test", "selected", "recall@20")),
                 ("test R@20, grid weights", "results.json", ("test", "router:grid", "recall@20")),
                 ("test R@20, uniform average", "results.json", ("test", "uniform_avg", "recall@20"))]
CHECKS = {
    "lightgcn": [("test R@20", "results.json", ("test", "recall@20"))],
    "pinsage": [("test R@20", "results.json", ("test", "recall@20"))],
    "graph_transformer": [("test R@20", "results.json", ("test", "recall@20")),
                          ("test RMSE", "results.json", ("test", "rmse"))],
    "popularity": [("test R@20", "results.json", ("test", "recall@20"))],
    "ease": [("lambda (chosen on expert_select)", "results.json", ("lam",)),
             ("test R@20", "results.json", ("test", "recall@20"))],
    "moe_router": [(f"test R@20, {m}", "results.json", ("test", "methods", m, "recall@20"))
                   for m in ("uniform", "moe", "router_counts")]
                  + [(f"val R@20 (all router_tune), {m}", "val_router_tune.json", ("methods", m, "recall@20"))
                     for m in ("uniform", "moe")],
    "intents": [(f"test R@20 {kind}, {mode}", "results.json", ("test", mode, f"recall_{kind}"))
                for mode, kind in (("uniform", "all"), ("balanced_bonus", "all"), ("familiar", "cont"),
                                   ("continuation_first", "cont"), ("discover", "disc"),
                                   ("uniform_filtered", "disc"))],
    "score_matrices": [],
    **{f"score_{c}": _SCORE_CHECKS for c in SCORE_CONFIGS},
}


def _get(d, path):
    for k in path:
        d = d[k]
    return d


def compare(step: str, run_dir) -> list[dict]:
    """Key numbers of a reproduced run next to the committed ones."""
    rows = []
    for label, fname, path in CHECKS[step]:
        new = _get(json.loads((Path(run_dir) / fname).read_text()), path)
        ref = _get(json.loads((ROOT / COMMITTED_DIR[step] / fname).read_text()), path)
        diff = new - ref if isinstance(new, (int, float)) and isinstance(ref, (int, float)) else None
        rows.append({"step": step, "metric": label, "reproduced": new, "committed": ref, "diff": diff})
    return rows


def run(steps=None, *, processed_dir="data/processed", out="runs/repro", retrain_experts=False, device=None,
        tiny=False, log=print) -> list[dict]:
    """Run the steps in order and return the comparison rows (also written to <out>/comparison.json).

    tiny: settings for the synthetic data (implies retraining the experts, since the released
    checkpoints are for the real data)."""
    steps = list(DEFAULT_STEPS if steps is None else steps)
    unknown = [s for s in steps if s not in OUT_DIR]
    if unknown:
        raise ValueError(f"unknown steps {unknown}; choose from {list(OUT_DIR)}")
    device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out, processed = Path(out), str(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, experts = [], {}
    save = lambda: (out / "comparison.json").write_text(json.dumps(rows, indent=2))   # after every step
    needs_experts = bool(NEEDS_EXPERTS & set(steps))
    if needs_experts and (retrain_experts or tiny):
        experts = train_experts(processed, out, device, tiny, log)
        for name, d in experts.items():
            rows += compare(name, d)
        save()
    elif needs_experts:
        experts = fetch_checkpoints(log)
    elif retrain_experts:
        log("[repro] no requested step uses the experts, so they are not retrained")
    for step in steps:
        t = time.time()
        log(f"[repro] {step}: reproducing {COMMITTED_DIR[step]}")
        rows += compare(step, run_step(step, processed, experts, out, device, tiny))
        save()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"[repro] {step}: done ({time.time() - t:.0f}s)")
    save()
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", nargs="+", default=None, help=f"default: all, in order ({' '.join(DEFAULT_STEPS)})")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--out", default="runs/repro")
    p.add_argument("--retrain-experts", action="store_true", help="retrain the three experts instead of downloading")
    p.add_argument("--device", default=None)
    a = p.parse_args(argv)
    rows = run(a.steps, processed_dir=a.processed_dir, out=a.out, retrain_experts=a.retrain_experts, device=a.device)
    for r in rows:
        diff = "" if r["diff"] is None else f"{r['diff']:+.4f}"
        print(f"{r['step']:22s} {r['metric']:42s} reproduced {r['reproduced']!s:>10.10} | "
              f"committed {r['committed']!s:>10.10} {diff}")


if __name__ == "__main__":
    main()
