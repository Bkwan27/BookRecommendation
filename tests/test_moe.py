"""MoE router: unit tests + an end-to-end run on the synthetic processed data with all three experts
saved in their trainers' run-dir formats and re-loaded through moe.experts."""
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from common.process import load_item_features, load_processed
from moe.router import Router, expert_dropout, load_balance, mix_scores, mix_star_logprob, uniform_gates


# ---------------------------------------------------------------- unit tests
def test_mixture_of_identical_experts_is_the_expert():
    lp = torch.randn(2, 3, 5).log_softmax(-1)
    lps = torch.stack([lp, lp], 2)
    g = torch.rand(2, 3, 2).softmax(-1)
    mix, ok = mix_star_logprob(g, lps, torch.tensor([True, True]))
    assert torch.allclose(mix, lp, atol=1e-5) and ok.all()
    only_first, ok = mix_star_logprob(g, torch.stack([lp, torch.zeros_like(lp)], 2), torch.tensor([True, False]))
    assert torch.allclose(only_first, lp, atol=1e-5) and ok.all()
    assert mix_star_logprob(g, lps, torch.tensor([False, False])) == (None, None)


def test_gates_respect_availability_and_balance():
    r = Router(4, 3)
    avail = torch.tensor([[True, False, True], [False, True, False]])
    g = r(torch.randn(2, 5, 4), avail)
    assert torch.allclose(g.sum(-1), torch.ones(2, 5)) and (g[0, :, 1] == 0).all() and (g[1, :, 1] == 1).all()
    valid = torch.ones(2, 5, dtype=torch.bool)
    assert torch.isclose(load_balance(uniform_gates(torch.ones(2, 3, dtype=torch.bool), 5), valid), torch.tensor(1.0))
    one_hot = torch.zeros(2, 5, 3); one_hot[..., 0] = 1
    assert torch.isclose(load_balance(one_hot, valid), torch.tensor(3.0))
    z = torch.tensor([[[1.0, 9.0, -1.0]]])
    assert torch.isclose(mix_scores(torch.tensor([[[0.5, 0.0, 0.5]]]), z, torch.tensor([[True, False, True]])),
                         torch.tensor(0.0))


def test_expert_dropout_keeps_one():
    avail = torch.ones(1000, 3, dtype=torch.bool)
    d = expert_dropout(avail, 0.9, torch.Generator().manual_seed(0))
    assert d.any(-1).all() and d.sum() < avail.sum()


# ---------------------------------------------------------------- experts saved like their trainers
@pytest.fixture(scope="module")
def runs(processed_dir, tmp_path_factory):
    from lightgcn import data as ldata
    from lightgcn.model import LightGCN, normalized_adj
    from pinsage.pinsage import Config as PCfg, fit as pfit
    from graphtransformer.features import book_features_from
    from graphtransformer.models.graph_transformer import GraphTransformerRecommender
    from common.negatives import corated_neighbors

    root = tmp_path_factory.mktemp("runs")
    data, feats = load_processed(processed_dir), load_item_features(processed_dir)
    fp = data["fingerprint"]
    torch.manual_seed(0)
    # LightGCN (lightgcn/train.py format)
    ds = ldata.load(str(processed_dir))
    lg = LightGCN(ds.n_users, ds.n_items, normalized_adj(ds.train, ds.n_users, ds.n_items), 8, 2)
    (root / "lgcn").mkdir()
    torch.save(lg.state_dict(), root / "lgcn" / "best.pt")
    (root / "lgcn" / "results.json").write_text(json.dumps({"fingerprint": fp, "select_role": "expert_select", "args": {"dim": 8, "layers": 2}}))
    # PinSAGE (pinsage/pinsage.py format)
    cfg = PCfg(data=str(processed_dir), out=str(root / "pinsage"), epochs=1, pairs_per_epoch=256,
               batch_size=128, num_negatives=16, num_walks=5, num_neighbors=3, dim=8,
               select_role="all")   # synthetic data has no published val split
    pm, _, _ = pfit(cfg, data, feats, torch.device("cpu"))
    (root / "pinsage").mkdir()
    torch.save(pm.state_dict(), root / "pinsage" / "model.pt")
    (root / "pinsage" / "results.json").write_text(json.dumps({"fingerprint": fp, "select_role": "expert_select", "config": asdict(cfg)}))
    # Graph transformer (graphtransformer/train_graph_transformer.py format)
    a = {"dim": 8, "heads": 2, "layers": 1, "dropout": 0.1, "id_dropout": 0.1, "graph_nbrs": 5, "max_context": 32}
    nb = corated_neighbors(data["train_all"], data["n_items"], k=5, n_users=data["n_users"])
    gt = GraphTransformerRecommender(book_features_from(feats), data["n_items"], d=8, heads=2, layers=1,
                                     nbrs=nb, n_graph_nbrs=5)
    (root / "gt").mkdir()
    torch.save({"model": gt.state_dict(), "args": a}, root / "gt" / "best.pt")
    (root / "gt" / "results.json").write_text(json.dumps({"fingerprint": fp, "select_role": "expert_select"}))
    return {"lightgcn": root / "lgcn", "pinsage": root / "pinsage", "graph_transformer": root / "gt"}, (lg, pm, gt)


def test_experts_round_trip_from_run_dirs(processed_dir, runs):
    from lightgcn.train import make_scorer
    from moe.experts import load_experts
    data = load_processed(processed_dir)
    paths, (lg, _, _) = runs
    experts = load_experts({k: str(v) for k, v in paths.items()}, data, processed_dir)
    users = np.arange(6)
    assert torch.allclose(experts[0].score_all(users), make_scorer(lg.eval())(users), atol=1e-5)
    for e in experts:
        s = e.score_all(users)
        assert s.shape == (6, data["n_items"]) and torch.isfinite(s).all(), e.name
    rl = experts[2].rating_logits(users, torch.zeros(6, 4, dtype=torch.long))
    assert rl.shape == (6, 4, 5) and experts[0].rating_logits(users, None) is None


def test_wrong_fingerprint_is_rejected(processed_dir, runs, tmp_path):
    from moe.experts import LightGCNExpert
    data = load_processed(processed_dir)
    paths, _ = runs
    bad = tmp_path / "lgcn"; bad.mkdir()
    (bad / "best.pt").write_bytes((paths["lightgcn"] / "best.pt").read_bytes())
    good = {"fingerprint": data["fingerprint"], "select_role": "expert_select", "args": {"dim": 8, "layers": 2}}
    for broken in ({**good, "fingerprint": "000000000000"},                       # other split
                   {k: v for k, v in good.items() if k != "fingerprint"},         # no fingerprint
                   {k: v for k, v in good.items() if k != "select_role"},         # selection unknown
                   {**good, "select_role": "all"},                                # selected on router users
                   {**good, "select_role": "router_fit"},
                   {**good, "select_role": "debug_max_users"}):
        (bad / "results.json").write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            LightGCNExpert.from_run(bad, data, processed_dir)
    (bad / "results.json").write_text(json.dumps(good))
    LightGCNExpert.from_run(bad, data, processed_dir)                             # the valid one loads


def test_router_candidates_do_not_leak(processed_dir, runs):
    from moe.candidates import build_router_data
    from moe.experts import load_experts
    from common.negatives import corated_neighbors
    data = load_processed(processed_dir)
    experts = load_experts({k: str(v) for k, v in runs[0].items()}, data, processed_dir)
    users = np.flatnonzero(np.diff(data["val"].indptr) > 0)[:10]
    nb = corated_neighbors(data["train_all"], data["n_items"], k=20, n_users=data["n_users"])
    rd = build_router_data(experts, data, users, nbrs=nb, n_random=8, n_hard=4, hard_rank=(2, 20))
    train = set(zip(data["train_all"]["user"].tolist(), data["train_all"]["item"].tolist()))
    val = {(u, i): r for u, i, r in zip(*(data["val_rows"][k].tolist() for k in ("user", "item", "rating")))}
    for j, u in enumerate(rd.users):
        for i, lab, ok in zip(rd.items[j].tolist(), rd.label[j].tolist(), rd.valid[j].tolist()):
            if not ok:
                continue
            assert (u, i) not in train, "a train-rated book is a router candidate"
            assert (lab == 0) == ((u, i) not in val) and (lab == 0 or val[(u, i)] == lab)
    assert torch.isfinite(rd.z[rd.valid]).all() and rd.has_head.tolist() == [False, False, True]


def test_train_router_end_to_end(processed_dir, runs, tmp_path, monkeypatch):
    import common.val_split as vs
    from moe.train_router import main
    data = load_processed(processed_dir)
    monkeypatch.setattr(vs, "SPLIT_DIR", tmp_path / "splits")
    vs.write_published(data)
    paths, _ = runs
    out = tmp_path / "moe"
    main(["--lightgcn", str(paths["lightgcn"]), "--pinsage", str(paths["pinsage"]),
          "--graph-transformer", str(paths["graph_transformer"]), "--processed-dir", str(processed_dir),
          "--epochs", "2", "--n-random", "8", "--n-hard", "4", "--hard-rank", "2", "10",
          "--batch-users", "16", "--eval-batch", "16", "--out", str(out), "--eval-tune-all"])
    res = json.loads((out / "results.json").read_text())
    assert res["fingerprint"] == data["fingerprint"]
    # --eval-tune-all: every method on all router_tune users with val targets (analysis file)
    val = json.loads((out / "val_router_tune.json").read_text())
    tune = vs.load_val_roles(data)["router_tune"]
    assert val["split"] == "val" and val["n_users"] == int((np.diff(data["val"].indptr)[tune] > 0).sum())
    assert set(val["methods"]) == set(res["test"]["methods"]) and "gates" in val
    methods = res["test"]["methods"]
    assert set(methods) == {"expert:lightgcn", "expert:pinsage", "expert:graph_transformer", "uniform",
                            "moe", "router_counts"}
    for m in methods.values():
        assert 0.0 <= m["recall@20"] <= 1.0
    best_single = max(methods[f"expert:{n}"]["recall@20"] for n in ("lightgcn", "pinsage", "graph_transformer"))
    assert res["test"]["oracle_best_expert_per_user"]["recall@20"] >= best_single - 1e-9
    for g in res["test"]["gates"]["moe"]["by_book_popularity_quintile"]:
        assert sum(g) == 0 or abs(sum(g) - 1) < 1e-4
    assert (out / "moe.pt").exists() and (out / "router_counts.pt").exists()


# ---------------------------------------------------------------- review fixes (PR #4)
def test_rating_loss_skips_candidates_whose_head_experts_are_hidden():
    """Expert dropout hiding the only rating-head expert must not add a ~27 NLL to the rating loss."""
    from common.losses import LossConfig, rating_loss_logprob, shared_objective
    lp_gt = torch.randn(2, 3, 5).log_softmax(-1)
    lp = torch.zeros(2, 3, 3, 5); lp[:, :, 2] = lp_gt
    g = torch.full((2, 3, 3), 1 / 3)
    g[1] = torch.tensor([0.5, 0.5, 0.0])                     # user 1: graph transformer hidden
    mix, ok = mix_star_logprob(g, lp, torch.tensor([False, False, True]))
    assert ok[0].all() and not ok[1].any() and torch.isfinite(mix).all()
    label = torch.tensor([[4, 2, 0], [5, 1, 0]]); valid = torch.ones(2, 3, dtype=torch.bool)
    cfg = LossConfig(w_graded=0, rating_weight=1.0)
    _, parts = shared_objective(torch.zeros(2, 3), label, valid, mix, cfg, star_valid=ok)
    only_user0 = rating_loss_logprob(lp_gt[:1], label[:1]).item()
    assert abs(parts["rating"] - only_user0) < 1e-5 and parts["rating"] < 5


def test_router_feature_unknown_year_is_neutral(processed_dir):
    from moe.features import FeatureBuilder
    data, feats = load_processed(processed_dir), load_item_features(processed_dir)
    vocab = [str(v) for v in feats["vocab_year_bucket"]]
    unknown = (feats["year_bucket"] == 0) | (feats["year_bucket"] == vocab.index("unknown"))
    assert unknown.any()                                     # the synthetic data has missing years
    fb = FeatureBuilder(data, feats, 3)
    b = fb.book.numpy()
    assert (b[unknown, 2] > 0).all() and (b[~unknown, 2] <= 0).all()      # flag column
    newest = feats["year_bucket"] == feats["year_bucket"][~unknown].max()
    assert b[unknown, 1].max() < b[newest, 1].min()          # not treated as the newest era


def test_tune_cache_is_checked_by_user_ids(processed_dir, runs):
    from moe.candidates import expert_z_all
    from moe.evaluate import evaluate_methods
    from moe.experts import load_experts
    data = load_processed(processed_dir)
    experts = load_experts({k: str(v) for k, v in runs[0].items()}, data, processed_dir)
    users = np.flatnonzero(np.diff(data["val"].indptr) > 0)[:8]
    other = np.flatnonzero(np.diff(data["val"].indptr) > 0)[8:16]
    wrong = {0: (other, expert_z_all(experts, other, data["seen_before_val"][other]))}
    a = evaluate_methods(experts, {}, data, "val", users, batch_users=8, z_cache=wrong)
    b = evaluate_methods(experts, {}, data, "val", users, batch_users=8)
    assert a["methods"] == b["methods"]                      # a mismatched cache entry is ignored
    with pytest.raises(ValueError):
        evaluate_methods(experts, {}, data, "test", np.zeros(0, np.int64))


def test_graph_transformer_debug_run_is_labelled_and_refused(processed_dir, tmp_path):
    from graphtransformer.train_graph_transformer import main as gt_main
    from moe.experts import GraphTransformerExpert
    out = tmp_path / "gt_debug"
    gt_main(["--processed-dir", str(processed_dir), "--max-users", "20", "--epochs", "1", "--dim", "8",
             "--heads", "2", "--layers", "1", "--graph-nbrs", "5", "--eval-users", "10", "--test-users", "10",
             "--batch-size", "16", "--hard-rank", "2", "10", "--device", "cpu", "--out", str(out)])
    res = json.loads((out / "results.json").read_text())
    assert res["select_role"] == "debug_max_users"
    with pytest.raises(ValueError):
        GraphTransformerExpert.from_run(out, load_processed(processed_dir), processed_dir)


# ---------------------------------------------------------------- score-matrix router (PR #8)
def test_score_matrix_pipeline_end_to_end(processed_dir, runs, tmp_path, monkeypatch):
    """moe.score_experts -> moe.score_ease / moe.score_rp3beta -> moe.train_score_router on the synthetic data, and the
    router refuses score matrices from runs that weren't selected on expert_select."""
    import common.val_split as vs
    from moe.score_ease import main as ease_main
    from moe.score_experts import main as score_main
    from moe.score_rp3beta import main as rp3_main
    from moe.train_score_router import main as router_main
    data = load_processed(processed_dir)
    monkeypatch.setattr(vs, "SPLIT_DIR", tmp_path / "splits")
    vs.write_published(data)
    paths, _ = runs
    scores = tmp_path / "scores"
    score_main(["--lightgcn", str(paths["lightgcn"]), "--pinsage", str(paths["pinsage"]),
                "--graph-transformer", str(paths["graph_transformer"]), "--processed-dir", str(processed_dir),
                "--out", str(scores), "--device", "cpu"])
    ease_main(["--processed-dir", str(processed_dir), "--out", str(scores), "--lams", "10", "100",
               "--device", "cpu"])
    rp3_main(["--processed-dir", str(processed_dir), "--out", str(scores), "--alphas", "1.0",
              "--betas", "0.0", "0.5", "--topks", "5", "0", "--device", "cpu"])
    meta = json.loads((scores / "meta.json").read_text())
    assert meta["fingerprint"] == data["fingerprint"]
    assert meta["ease"]["lam"] in (10, 100)                 # rp3beta re-reads meta, keeping ease's entry
    for e in ("lightgcn", "pinsage", "graph_transformer", "ease", "rp3beta"):
        assert meta[e]["select_role"] == "expert_select"
        assert np.load(scores / f"{e}.npy").shape == (data["n_users"], data["n_items"])

    out = tmp_path / "router"
    common = ["--processed-dir", str(processed_dir), "--scores", str(scores), "--n-rand", "8",
              "--n-hard", "4", "--hard-pool", "20", "--epochs", "2", "--batch-size", "16",
              "--grid-step", "0.5", "--device", "cpu"]
    router_main(common + ["--experts", "lightgcn", "pinsage", "graph_transformer", "ease", "rp3beta", "--init", "grid",
                          "--loss", "listwise", "--out", str(out)])
    res = json.loads((out / "results.json").read_text())
    assert res["fingerprint"] == data["fingerprint"]
    assert (res["fit_role"], res["select_role"]) == ("router_fit", "router_tune")
    roles = vs.load_val_roles(data)
    assert res["n_fit_users"] == len(roles["router_fit"])
    assert res["grid_split"] == "half"                       # grid and selection users are disjoint halves
    assert res["n_grid_users"] + res["n_sel_users"] == len(roles["router_tune"])
    for name in ("expert:lightgcn", "expert:ease", "expert:rp3beta", "uniform_avg", "router:grid", "moe"):
        assert 0.0 <= res["test"][name]["recall@20"] <= 1.0
    assert res["test"]["selected"]["method"] in res["sel_val"]

    meta["pinsage"]["select_role"] = None                    # e.g. scores from a pre-roles run
    (scores / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        router_main(common + ["--out", str(tmp_path / "refused")])
