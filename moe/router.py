"""MoE router: g(u, v) = softmax(MLP(phi(u, v))) over the available experts.

    score(u, v)   = sum_i g_i * z_i(u, v)            z_i = per-user standardised expert score
    P(r | u, v)   = sum_i g_i' * P_i(r | u, v)       over experts that have a rating head (g renormalised)

Trained with the shared objective (common.losses) plus a load-balancing penalty
    L_bal = E * sum_i mean(g_i)^2       (= 1 when usage is uniform, = E when one expert takes all)
and expert dropout (randomly hide experts per user) so it does not collapse onto one expert and
can serve users for whom an expert is unavailable.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Router(nn.Module):
    def __init__(self, n_features: int, n_experts: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.n_experts = n_experts
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_experts))

    def forward(self, phi: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
        """phi [B, C, F], avail [B, E] bool -> gates [B, C, E] (0 on unavailable experts)."""
        logits = self.net(phi).masked_fill(~avail[:, None, :], float("-inf"))
        return logits.softmax(-1)


def uniform_gates(avail: torch.Tensor, n_cand: int) -> torch.Tensor:
    g = avail.float() / avail.float().sum(-1, keepdim=True).clamp(min=1)
    return g[:, None, :].expand(-1, n_cand, -1)


def mix_scores(g: torch.Tensor, z: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    z = torch.where(avail[:, None, :] & torch.isfinite(z), z, torch.zeros_like(z))
    return (g * z).sum(-1)


def mix_star_logprob(g: torch.Tensor, lp: torch.Tensor, has_head: torch.Tensor):
    """g [B,C,E], lp [B,C,E,5] log P_i(stars), has_head [E] bool.

    Returns (log of the mixture [B,C,5], defined [B,C] bool), or (None, None) if no expert has a
    rating head. ``defined`` is False where every rating-head expert has gate 0 (e.g. hidden by
    expert dropout); the mixture there is meaningless and must be left out of the rating loss.
    Note: with a single rating-head expert its renormalised weight is 1 wherever it is available,
    so the mixture does not depend on the gates and the rating term gives the router no gradient.
    """
    if not bool(has_head.any()):
        return None, None
    w = g * has_head.to(g.device).float()
    total = w.sum(-1, keepdim=True)
    defined = total[..., 0] > 0
    w = w / total.clamp(min=1e-12)
    w = torch.where(defined[..., None], w, has_head.to(g.device).float().expand_as(w))   # finite filler
    lp = torch.where(has_head.to(lp.device)[None, None, :, None], lp, torch.zeros_like(lp))
    mix = torch.logsumexp(torch.log(w.clamp(min=1e-12))[..., None] + lp, dim=-2)
    return mix, defined


def load_balance(g: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    m = valid[..., None].float()
    mean_g = (g * m).sum((0, 1)) / m.sum().clamp(min=1)
    return g.shape[-1] * (mean_g ** 2).sum()


def expert_dropout(avail: torch.Tensor, p: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Hide each available expert with prob p, per user; a user always keeps at least one."""
    if p <= 0:
        return avail
    drop = torch.rand(avail.shape, generator=generator) < p
    new = avail & ~drop.to(avail.device)
    return torch.where(new.any(-1, keepdim=True), new, avail)
