"""Intent-aware routing (moe/intents.py) on the synthetic processed data."""
import json

import numpy as np
import pytest
import torch

from common.process import load_item_features, load_processed
from test_moe import runs  # noqa: F401  (fixture: the three experts saved in their run-dir formats)


def test_continuation_mask_and_target_split(processed_dir):
    from moe.intents import Continuation
    data, feats = load_processed(processed_dir), load_item_features(processed_dir)
    cont = Continuation(data, feats)
    users = np.arange(6)
    m = cont.mask(users).numpy()
    tr = data["train_all"]
    for j, u in enumerate(users):
        books = tr["item"][tr["user"] == u]
        authors = {a for a in feats["author"][books] if a > 0}
        series = {s for s in feats["series"][books] if s > 0}
        expect = np.array([(feats["author"][i] in authors) or (feats["series"][i] in series)
                           for i in range(data["n_items"])])
        assert (m[j] == expect).all()
    rows = data["val"][users]
    c, d = Continuation.split_targets(rows, cont.mask(users))
    assert (c + d - rows).nnz == 0 and c.multiply(d).nnz == 0           # an exact partition


def test_weight_grid():
    from moe.intents import weight_grid
    g = weight_grid(3, 0.25)
    assert all(abs(sum(w) - 1) < 1e-6 for w in g) and (1 / 3, 1 / 3, 1 / 3) in g
    assert (1.0, 0.0, 0.0) in g and len(g) == 16


def test_modes_behave_and_are_chosen_on_router_fit(processed_dir, runs, tmp_path, monkeypatch):  # noqa: F811
    import common.val_split as vs
    import moe.intents as mi
    from moe.experts import load_experts
    data, feats = load_processed(processed_dir), load_item_features(processed_dir)
    monkeypatch.setattr(vs, "SPLIT_DIR", tmp_path / "splits")
    vs.write_published(data)
    roles = vs.load_val_roles(data)
    experts = load_experts({k: str(v) for k, v in runs[0].items()}, data, processed_dir)
    scorer = mi.IntentScorer(experts, data, feats, batch_users=8)
    grid = mi.weight_grid(3, 0.5)
    fit = scorer.grid_pass(roles["router_fit"], "val", grid, pair_grid=True, log=lambda *_: None)
    modes = mi.select_modes(fit, grid)
    assert set(modes) == {"balanced", "familiar", "discover", "balanced_split", "uniform"}
    res = scorer.evaluate_modes(roles["router_tune"], "val", modes, mi.popularity_percentile(data))
    assert res["discover"]["cont_share"] == 0.0                         # never recommends continuation books
    assert res["familiar"]["cont_share"] >= res["discover"]["cont_share"]
    for r in res.values():
        assert 0 <= r["recall_all"] <= 1 and 0 < r["coverage"] <= 1
    rec = mi.IntentRecommender(experts, data, feats, modes)
    top = rec.recommend(roles["router_tune"][:3], "discover", k=5)
    cmask = scorer.cont.mask(roles["router_tune"][:3]).numpy()
    assert top.shape == (3, 5)
    assert not np.take_along_axis(cmask, np.maximum(top, 0), 1)[top >= 0].any()   # -1 = no eligible book

    # the CLI selects on router_fit users only and evaluates test once
    calls = []
    orig = mi.IntentScorer.grid_pass

    def spy(self, users, split, *a, **k):
        calls.append((split, set(users.tolist())))
        return orig(self, users, split, *a, **k)

    monkeypatch.setattr(mi.IntentScorer, "grid_pass", spy)
    out = tmp_path / "intents"
    mi.main(["--lightgcn", str(runs[0]["lightgcn"]), "--pinsage", str(runs[0]["pinsage"]),
             "--graph-transformer", str(runs[0]["graph_transformer"]), "--processed-dir", str(processed_dir),
             "--grid-step", "0.5", "--fit-users", "0", "--batch-users", "8", "--device", "cpu", "--out", str(out)])
    assert len(calls) == 1 and calls[0][0] == "val" and calls[0][1] <= set(roles["router_fit"].tolist())
    res = json.loads((out / "results.json").read_text())
    assert res["fingerprint"] == data["fingerprint"] and set(res["test"]) == set(res["modes"])
    assert res["test"]["discover"]["cont_share"] == 0.0 and len(res["tradeoff_curve_val"]) == 11
    assert (out / "tradeoff_val.png").exists()
