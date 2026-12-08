"""Adapters that give every trained expert the same interface (common.expert.Expert):

    score_all(users)              -> [B, n_items] ranking scores from TRAIN history only
    rating_logits(users, items)   -> [B, C, 5] star logits, or None if the expert has no rating head

Each adapter can be built from an in-memory model (tests) or from the run directory its trainer
writes (``from_run``). Experts are frozen: everything runs in eval mode under no_grad.

    LightGCN           lightgcn/train.py            runs/<name>/best.pt + results.json["args"]
    PinSAGE            pinsage/pinsage.py           runs/pinsage/model.pt + results.json["config"]
    Graph transformer  graphtransformer/train_...   runs/<name>/best.pt {"model", "args"}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from common.process import DEFAULT_PROCESSED, load_item_features, load_processed


def _check_run(run_dir: Path, data: dict) -> dict:
    """Refuse runs the router must not use (README invariants 1, 11, 13):
    a different or missing split fingerprint, or a checkpoint not selected on expert_select users
    (selecting on all val users, or on router_fit / router_tune users, leaks into the router)."""
    res = json.loads((run_dir / "results.json").read_text())
    fp = res.get("fingerprint")
    if fp is None:
        raise ValueError(f"{run_dir}/results.json has no fingerprint; re-run with the current trainer")
    if fp != data["fingerprint"]:
        raise ValueError(f"{run_dir} was trained on split {fp}, not {data['fingerprint']}")
    role = res.get("select_role")
    if role != "expert_select":
        raise ValueError(f"{run_dir} selected its checkpoint on {role!r} val users, not 'expert_select'; "
                         "the router would be fit / tuned on users the expert was selected on")
    return res


class LightGCNExpert:
    name = "lightgcn"
    has_rating_head = False

    def __init__(self, model, device="cpu"):
        model.eval()
        with torch.no_grad():
            U, I = model.embeddings()
        self.U, self.I = U.to(device), I.to(device)

    @torch.no_grad()
    def score_all(self, users: np.ndarray) -> torch.Tensor:
        return self.U[torch.as_tensor(users, device=self.U.device)] @ self.I.T

    def rating_logits(self, users, items):
        return None

    @classmethod
    def from_run(cls, run_dir, data: dict, data_dir=DEFAULT_PROCESSED, device="cpu"):
        from lightgcn import data as ldata
        from lightgcn.model import LightGCN, normalized_adj
        run_dir = Path(run_dir)
        args = _check_run(run_dir, data)["args"]
        ds = ldata.load(str(data_dir))
        model = LightGCN(ds.n_users, ds.n_items, normalized_adj(ds.train, ds.n_users, ds.n_items),
                         args["dim"], args["layers"])
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
        return cls(model, device)


class PinSageExpert:
    name = "pinsage"
    has_rating_head = False

    def __init__(self, model, hist, device="cpu"):
        from pinsage.pinsage import scorer
        model.to(device)
        self._score = scorer(model, hist)
        model.eval()        # scorer() switches the model back to train mode; the expert is frozen

    @torch.no_grad()
    def score_all(self, users: np.ndarray) -> torch.Tensor:
        return self._score(np.asarray(users))

    def rating_logits(self, users, items):
        return None

    @classmethod
    def from_run(cls, run_dir, data: dict, data_dir=DEFAULT_PROCESSED, device="cpu"):
        from pinsage.pinsage import Config, PinSage, history
        run_dir = Path(run_dir)
        cfg = Config(**_check_run(run_dir, data)["config"])
        feats = load_item_features(data_dir)
        n = data["n_items"]
        dummy = np.zeros((n, cfg.num_neighbors), np.int64)      # real neighbours come from the state dict
        model = PinSage(feats, dummy, dummy.astype(np.float32), cfg)
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
        hist = history(data["train_edges"], data["n_users"], n, cfg.recent)
        return cls(model, hist, device)


class GraphTransformerExpert:
    name = "graph_transformer"
    has_rating_head = True

    def __init__(self, model, ds, device="cpu", max_context: int = 160, cand_chunk: int = 2500):
        from graphtransformer.evaluate import _encode_users, make_score_fn
        self.model, self.ds, self.device, self.max_context = model.to(device).eval(), ds, device, max_context
        with torch.no_grad():
            self._score, self.E = make_score_fn(self.model, ds, device=device, max_context=max_context,
                                                cand_chunk=cand_chunk)
        self._encode = _encode_users

    @torch.no_grad()
    def score_all(self, users: np.ndarray) -> torch.Tensor:
        return self._score(np.asarray(users))

    @torch.no_grad()
    def rating_logits(self, users: np.ndarray, items: torch.Tensor) -> torch.Tensor:
        tokens, mask = self._encode(self.model, self.E, self.ds, np.asarray(users), self.max_context, self.device)
        items = torch.as_tensor(items, device=self.device).clamp(min=0)
        return self.model.score(self.E, tokens, mask, items)[1]

    @classmethod
    def from_run(cls, run_dir, data: dict, data_dir=DEFAULT_PROCESSED, device="cpu"):
        from graphtransformer.data import from_processed
        from graphtransformer.features import book_features_from
        from graphtransformer.models.graph_transformer import GraphTransformerRecommender
        run_dir = Path(run_dir)
        _check_run(run_dir, data)
        ck = torch.load(run_dir / "best.pt", map_location="cpu")
        a = ck["args"]
        n = data["n_items"]
        nbrs = np.zeros((n, max(a["graph_nbrs"], 1)), np.int64) if a["graph_nbrs"] > 0 else None
        model = GraphTransformerRecommender(
            book_features_from(load_item_features(data_dir)), n, d=a["dim"], heads=a["heads"],
            layers=a["layers"], dropout=a["dropout"], id_dropout=a["id_dropout"], nbrs=nbrs,
            n_graph_nbrs=max(a["graph_nbrs"], 1))
        model.load_state_dict(ck["model"])
        return cls(model, from_processed(data), device, max_context=a["max_context"])


def _ease_adapter():
    from .ease import EASEExpert
    return EASEExpert


ADAPTERS = {"lightgcn": LightGCNExpert, "pinsage": PinSageExpert, "graph_transformer": GraphTransformerExpert}


def load_experts(runs: dict[str, str], data: dict | None = None, data_dir=DEFAULT_PROCESSED,
                 device="cpu") -> list:
    """runs: {"lightgcn": "runs/lgcn_...", "pinsage": "runs/pinsage", "graph_transformer": "runs/gt"}."""
    data = data or load_processed(data_dir)
    adapters = {**ADAPTERS, "ease": _ease_adapter()}
    return [adapters[name].from_run(path, data, data_dir, device) for name, path in runs.items()]
