"""Graph-transformer use of the SHARED objective (common/losses.py).

The graph transformer scores, per user, [hidden train targets | to-read (ablation) | sampled
negatives]. This module only turns that batch layout into the shared candidate/label format.
"""
from __future__ import annotations

import torch

from common.losses import (POS_NO_STARS, SAMPLED_NEG, STARS, LossConfig, bpr_loss,  # noqa: F401
                           expected_rating, graded_loss, rating_loss, shared_objective)


def objective(score, logits, batch, cfg: LossConfig) -> tuple[torch.Tensor, dict]:
    """``score``/``logits`` are over ``batch.cand_book`` = [targets | to-read | negatives]."""
    rt = batch.tgt_rating
    label = torch.cat([rt, torch.full_like(batch.read_book, POS_NO_STARS),
                       torch.full_like(batch.neg_book, SAMPLED_NEG)], 1)
    valid = torch.cat([rt > 0, batch.read_mask, batch.neg_mask], 1)
    return shared_objective(score, label, valid, logits.log_softmax(-1), cfg)
