"""The shared objective (common/losses.py)."""
import numpy as np
import torch
import torch.nn.functional as F

from common.losses import LossConfig, bpr_loss, graded_loss, rating_loss, shared_objective
from common.negatives import PairSet, corated_neighbors, sample_negatives


def test_shared_objective_hand_example():
    # one user; candidates: 5-star target, 1-star target, sampled negative, padding
    score = torch.tensor([[2.0, 0.0, 1.0, 9.0]])
    label = torch.tensor([[5, 1, 0, 0]])
    valid = torch.tensor([[True, True, True, False]])
    cfg = LossConfig(w_dislike=1.0, w_graded=0.5, rating_weight=0.0)
    total, parts = shared_objective(score, label, valid, None, cfg)
    sp_ = F.softplus
    bpr = (sp_(torch.tensor(-2.0)) + sp_(torch.tensor(-1.0))) / 2      # 5* vs 1*, 5* vs sampled
    graded = sp_(torch.tensor(-2.0))                                    # 5 - 1 >= 2
    assert np.isclose(parts["bpr"], bpr.item()) and np.isclose(parts["graded"], graded.item())
    assert np.isclose(total.item(), (bpr + 0.5 * graded).item())


def test_padding_and_3_stars_are_neutral_in_bpr():
    score = torch.tensor([[1.0, 5.0, 0.0]])
    label = torch.tensor([[4, 3, 0]])                  # a 3-star book is neither positive nor negative
    valid = torch.tensor([[True, True, True]])
    _, parts = shared_objective(score, label, valid, None, LossConfig(w_graded=0, rating_weight=0))
    assert np.isclose(parts["bpr"], F.softplus(torch.tensor(-1.0)).item())


def test_rating_loss_takes_logprobs_of_mixtures():
    logits = torch.randn(2, 3, 5)
    rating = torch.tensor([[5, 0, 2], [1, 3, 0]])
    a = rating_loss(logits, rating)
    lp = logits.log_softmax(-1)
    mix = torch.log(0.5 * lp.exp() + 0.5 * lp.exp())   # mixture of identical experts == the expert
    from common.losses import rating_loss_logprob
    assert torch.isclose(a, rating_loss_logprob(mix, rating), atol=1e-6)


def test_graph_transformer_objective_matches_previous_formula():
    """The refactor onto common.losses must not change the graph transformer's loss."""
    from graphtransformer.losses import objective
    from graphtransformer.sampling import Batch
    g = torch.Generator().manual_seed(0)
    B, T, R, N = 4, 6, 2, 5
    tgt_rating = torch.randint(0, 6, (B, T), generator=g)
    read_mask = torch.rand(B, R, generator=g) > 0.5
    neg_mask = torch.rand(B, N, generator=g) > 0.2
    z = lambda *s: torch.zeros(*s, dtype=torch.long)
    batch = Batch(users=z(B), ctx_book=z(B, 1), ctx_rating=z(B, 1), ctx_recency=z(B, 1),
                  ctx_mask=torch.ones(B, 1, dtype=torch.bool), tgt_book=z(B, T), tgt_rating=tgt_rating,
                  read_book=z(B, R), read_mask=read_mask, neg_book=z(B, N), neg_mask=neg_mask,
                  neg_is_hard=torch.zeros(B, N, dtype=torch.bool))
    score = torch.randn(B, T + R + N, generator=g)
    logits = torch.randn(B, T + R + N, 5, generator=g)
    cfg = LossConfig()
    new, _ = objective(score, logits, batch, cfg)

    # previous implementation, verbatim in structure
    s_t, s_r, s_n = score[:, :T], score[:, T:T + R], score[:, T + R:]
    pos_score, pos_mask = torch.cat([s_t, s_r], 1), torch.cat([tgt_rating >= 4, read_mask], 1)
    disliked = (tgt_rating > 0) & (tgt_rating <= 2)
    neg_score = torch.cat([s_n, s_t], 1)
    neg_weight = torch.cat([neg_mask.float(), disliked.float()], 1)
    old = (bpr_loss(pos_score, pos_mask, neg_score, neg_weight)
           + 0.5 * graded_loss(s_t, tgt_rating, 2) + 0.5 * rating_loss(logits[:, :T], tgt_rating))
    assert torch.isclose(new, old, atol=1e-6)


def test_sample_negatives_respects_known_and_hard_ranks():
    rng = np.random.default_rng(0)
    n_users, n_items = 30, 40
    u = rng.integers(0, n_users, 400); i = rng.integers(0, n_items, 400)
    known = PairSet(u, i, n_items)
    nbrs = corated_neighbors({"user": u, "item": i}, n_items, k=20, n_users=n_users)
    users = np.arange(n_users)
    anchors = [i[u == x] for x in users]
    neg, valid, hard = sample_negatives(users, anchors, known, n_items, rng, n_random=6, n_hard=4,
                                        nbrs=nbrs, hard_rank=(2, 10))
    assert neg.shape == (n_users, 10) and hard[:, 6:].all() and not hard[:, :6].any()
    U = np.repeat(users[:, None], 10, 1)
    assert not known.contains(U[valid], neg[valid]).any()
