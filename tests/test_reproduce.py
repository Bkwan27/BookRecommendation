"""moe/reproduce.py: every step uses the arguments its committed run recorded, and runs end to end."""
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from common.process import load_processed
from moe import reproduce as R

ROOT = Path(__file__).resolve().parent.parent
# where a reproduced run writes, and the device, are allowed to differ; --eval-tune-all is new
IGNORE = {"out", "scores", "device", "eval_tune_all"}
COMMITTED_EXPERTS = {k: v[0] for k, v in R.CHECKPOINTS.items()}


def _norm(v):
    return list(v) if isinstance(v, tuple) else v


def diffs(parsed: dict, committed: dict) -> dict:
    return {k: (parsed.get(k), committed.get(k)) for k in set(parsed) | set(committed)
            if k not in IGNORE and _norm(parsed.get(k)) != _norm(committed.get(k))}


def committed(run_dir, key="args"):
    return json.loads((ROOT / run_dir / "results.json").read_text())[key]


def test_expert_arguments_match_the_committed_runs():
    from graphtransformer.train_graph_transformer import parse_args as gt_args
    from lightgcn.train import parse_args as lgcn_args
    assert diffs(vars(lgcn_args(R.expert_argv("lightgcn", "data/processed", "OUT", "cuda"))),
                 committed("runs/lgcn_L3_d64")) == {}
    assert diffs(vars(gt_args(R.expert_argv("graph_transformer", "data/processed", "OUT", "cuda"))),
                 committed("runs/gt_d64_L2")) == {}
    assert diffs(asdict(R.pinsage_config("data/processed", "OUT")),
                 committed("runs/pinsage_sweep/lr3e-4", "config")) == {}


@pytest.mark.parametrize("step", [s for s in R.DEFAULT_STEPS if s != "score_matrices"])
def test_step_arguments_match_the_committed_run(step):
    from lightgcn.train import parse_args as lgcn_args
    from moe.ease import parse_args as ease_args
    from moe.intents import parse_args as intents_args
    from moe.train_router import parse_args as router_args
    from moe.train_score_router import parse_args as score_args
    parse = {"popularity": lgcn_args, "ease": ease_args, "moe_router": router_args,
             "intents": intents_args}.get(step, score_args)
    argv = R.step_argv(step, "data/processed", COMMITTED_EXPERTS, Path("OUT"), "cuda")
    d = diffs(vars(parse(argv)), committed(R.COMMITTED_DIR[step]))
    if step == "popularity":     # the baseline selects nothing; --select_role didn't exist when it was run
        d.pop("select_role", None)
    assert d == {}


def test_fetch_checkpoints_replaces_a_corrupt_file(tmp_path, monkeypatch):
    import hashlib
    good = b"released checkpoint"
    monkeypatch.setattr(R, "ROOT", tmp_path)
    monkeypatch.setattr(R, "CHECKPOINTS", {"lightgcn": ("runs/x", "x.pt", "best.pt", hashlib.sha256(good).hexdigest())})
    calls = []

    def fake_urlretrieve(url, path):
        calls.append(url)
        Path(path).write_bytes(good)
    monkeypatch.setattr(R.urllib.request, "urlretrieve", fake_urlretrieve)
    (tmp_path / "runs" / "x").mkdir(parents=True)
    assert R.fetch_checkpoints(log=lambda *_: None) == {"lightgcn": "runs/x"} and len(calls) == 1
    ckpt = tmp_path / "runs" / "x" / "best.pt"
    ckpt.write_bytes(b"truncated")                      # an interrupted or stale copy
    R.fetch_checkpoints(log=lambda *_: None)
    assert len(calls) == 2 and ckpt.read_bytes() == good and not ckpt.with_name("best.pt.part").exists()


def test_every_step_runs_on_the_synthetic_data(processed_dir, tmp_path, monkeypatch):
    import common.val_split as vs
    monkeypatch.setattr(vs, "SPLIT_DIR", tmp_path / "splits")
    vs.write_published(load_processed(processed_dir))
    out = tmp_path / "repro"
    rows = R.run(None, processed_dir=processed_dir, out=out, device="cpu", tiny=True, log=lambda *_: None)
    steps = {r["step"] for r in rows}
    assert steps == set(R.DEFAULT_STEPS) - {"score_matrices"} | set(R.RETRAIN_DIRS)
    # every check found its key in the reproduced run AND in the committed (real-data) run
    assert all(r["reproduced"] is not None and r["committed"] is not None for r in rows)
    assert json.loads((out / "comparison.json").read_text()) == rows
    assert (out / "moe" / "val_router_tune.json").exists()
    with pytest.raises(ValueError):
        R.run(["no_such_step"], processed_dir=processed_dir, out=out, tiny=True)
