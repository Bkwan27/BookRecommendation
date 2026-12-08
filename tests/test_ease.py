"""EASE expert (moe/ease.py) on the synthetic processed data."""
import json

import numpy as np
import torch

from common.process import load_processed


def test_ease_closed_form_and_run_dir(processed_dir, tmp_path, monkeypatch):
    import common.val_split as vs
    from moe.ease import EASEExpert, design_matrix, ease_B, main
    from moe.experts import load_experts
    data = load_processed(processed_dir)
    monkeypatch.setattr(vs, "SPLIT_DIR", tmp_path / "splits")
    vs.write_published(data)

    X = design_matrix(data, "pos")
    B = ease_B(X, 10.0)
    assert B.shape == (data["n_items"], data["n_items"]) and torch.all(B.diagonal() == 0)
    # closed form: B minimises ||X - XB||^2 + lam ||B||^2 under diag(B) = 0, so it reconstructs X
    # better than the zero matrix
    Xd = torch.as_tensor(X.toarray())
    assert torch.linalg.norm(Xd - Xd @ B) < torch.linalg.norm(Xd)

    out = tmp_path / "ease"
    main(["--processed-dir", str(processed_dir), "--out", str(out), "--lams", "10", "100", "--variants", "pos", "all"])
    res = json.loads((out / "results.json").read_text())
    assert res["fingerprint"] == data["fingerprint"] and res["select_role"] == "expert_select"
    assert {(s["variant"], s["lam"]) for s in res["sweep"]} == {("pos", 10), ("pos", 100), ("all", 10), ("all", 100)}
    best = max(res["sweep"], key=lambda s: s["recall@20"])
    assert (res["variant"], res["lam"]) == (best["variant"], best["lam"])        # chosen on expert_select
    e = load_experts({"ease": str(out)}, data, processed_dir)[0]
    s = e.score_all(np.arange(5))
    assert isinstance(e, EASEExpert) and s.shape == (5, data["n_items"]) and torch.isfinite(s).all()
