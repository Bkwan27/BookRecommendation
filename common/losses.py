"""The SHARED objective (README invariant 7), used by every expert and by the MoE router.

    L = L_BPR + w_graded * L_graded + lambda * L_rating          (defaults: 0.5, 0.5)

Everything is expressed over per-user CANDIDATE LISTS, so any model can use it: score a set of
candidate books for each user and label every candidate.

    label  -1   positive without a star value (only the to_read ablation)
            0   sampled negative: an unrated book (random or hard)
          1..5  an observed rating (a hidden train target, or a val rating for the router)
    valid       False = padding

L_BPR    personalised BPR (CS224W lec. 11). Per user, every positive must outscore every
         negative; mean within the user, then over users (matches the per-user Recall@K).
           positives: label >= pos_threshold (4-5 stars), or -1
           negatives: label 0 (weight 1) and 1..dislike_threshold (read-and-disliked, w_dislike)
L_graded within-user pairs of observed ratings whose gap is >= graded_min_gap (e.g. 5 > 3)
L_rating NLL of the observed star under the model's star distribution (5-class cross-entropy),
         or MSE of the expected rating. Takes LOG-PROBABILITIES, so the router can pass the log of
         a mixture of expert distributions.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

STARS = torch.arange(1, 6, dtype=torch.float32)
POS_NO_STARS, SAMPLED_NEG = -1, 0


@dataclass
class LossConfig:
    pos_threshold: int = 4
    dislike_threshold: int = 2
    w_dislike: float = 1.0
    w_graded: float = 0.5
    graded_min_gap: int = 2
    rating_weight: float = 0.5       # lambda
    rating_loss: str = "ce"          # "ce" | "mse"


def _per_user_mean(loss: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """loss/weight: [B, ...]. Weighted mean within each user, then mean over users with pairs."""
    w = weight.flatten(1)
    num = (loss.flatten(1) * w).sum(1)
    den = w.sum(1)
    has = den > 0
    if not has.any():
        return loss.sum() * 0.0
    return (num[has] / den[has]).mean()


def bpr_loss(pos_score, pos_mask, neg_score, neg_weight):
    """pos_score [B,P], pos_mask [B,P], neg_score [B,N], neg_weight [B,N] (0 = invalid)."""
    diff = pos_score.unsqueeze(2) - neg_score.unsqueeze(1)          # [B,P,N]
    w = pos_mask.unsqueeze(2).float() * neg_weight.unsqueeze(1)
    return _per_user_mean(F.softplus(-diff), w)


def graded_loss(score, rating, min_gap: int):
    """Within-user pairs (i, j) with rating_i - rating_j >= min_gap; rating <= 0 = not rated."""
    valid = rating > 0
    gap = rating.unsqueeze(2) - rating.unsqueeze(1)                  # [B,T,T]
    w = ((gap >= min_gap) & valid.unsqueeze(2) & valid.unsqueeze(1)).float()
    diff = score.unsqueeze(2) - score.unsqueeze(1)
    return _per_user_mean(F.softplus(-diff), w)


def expected_rating_from_logprob(logprob: torch.Tensor) -> torch.Tensor:
    return (logprob.exp() * STARS.to(logprob.device)).sum(-1)


def expected_rating(logits: torch.Tensor) -> torch.Tensor:
    return expected_rating_from_logprob(logits.log_softmax(-1))


def rating_loss_logprob(logprob, rating, kind: str = "ce"):
    """logprob [B,C,5] (log P(1..5 stars)), rating [B,C] in 1..5 (<= 0 = not rated)."""
    valid = rating > 0
    if not valid.any():
        return logprob.sum() * 0.0
    lp, r = logprob[valid], rating[valid]
    if kind == "ce":
        return F.nll_loss(lp, r - 1)
    if kind == "mse":
        return F.mse_loss(expected_rating_from_logprob(lp), r.float())
    raise ValueError(kind)


def rating_loss(logits, rating, kind: str = "ce"):
    """Same as rating_loss_logprob, from raw logits."""
    return rating_loss_logprob(logits.log_softmax(-1), rating, kind)


def shared_objective(score: torch.Tensor, label: torch.Tensor, valid: torch.Tensor,
                     star_logprob: torch.Tensor | None, cfg: LossConfig,
                     star_valid: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """score [B,C] ranking scores, label [B,C] (see module doc), valid [B,C] bool,
    star_logprob [B,C,5] or None (a model without a rating head skips L_rating),
    star_valid [B,C] bool or None: where star_logprob is defined (e.g. the router's mixture is
    undefined for a candidate whose rating-head experts were all hidden by expert dropout)."""
    label = torch.where(valid, label, torch.full_like(label, -100))
    pos = (label >= cfg.pos_threshold) | (label == POS_NO_STARS)
    disliked = (label >= 1) & (label <= cfg.dislike_threshold)
    neg_w = (label == SAMPLED_NEG).float() + disliked.float() * cfg.w_dislike
    rated = torch.where(label >= 1, label, torch.zeros_like(label))

    l_bpr = bpr_loss(score, pos, score, neg_w)
    zero = score.sum() * 0.0
    l_graded = graded_loss(score, rated, cfg.graded_min_gap) if cfg.w_graded > 0 else zero
    l_rating = zero
    if cfg.rating_weight > 0 and star_logprob is not None:
        star_rated = rated if star_valid is None else torch.where(star_valid, rated, torch.zeros_like(rated))
        l_rating = rating_loss_logprob(star_logprob, star_rated, cfg.rating_loss)
    total = l_bpr + cfg.w_graded * l_graded + cfg.rating_weight * l_rating
    return total, {"loss": total.item(), "bpr": l_bpr.item(), "graded": l_graded.item(),
                   "rating": l_rating.item()}
