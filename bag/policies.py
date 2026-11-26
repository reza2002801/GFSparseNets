"""Softplus sparse policy head for GFSparseNet on the Bag MDP."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

EPS = 1e-12
NEG = -1e9


def _lam_from_mask(mask: torch.Tensor) -> torch.Tensor:
    n_valid = mask.float().sum(-1, keepdim=True).clamp(min=1.0)
    return mask.float() / n_valid


def _nu_all_active(Q: torch.Tensor, mask: torch.Tensor, lam: torch.Tensor, beta: float) -> torch.Tensor:
    """nu of the all-active linear solve: sum_a lam_a (Q_a - nu) = 2 beta."""
    Q0 = torch.where(mask, Q, torch.zeros_like(Q))
    lam_sum = lam.sum(-1).clamp(min=EPS)
    return ((lam * Q0).sum(-1) - 2.0 * beta) / lam_sum


def _bisect_decreasing(g_fn, lo: torch.Tensor, hi: torch.Tensor, iters: int = 40) -> torch.Tensor:
    """Bisect a row-wise decreasing g(nu)=0 on a bracket known to contain the root."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        pos = g_fn(mid) > 0
        lo = torch.where(pos, mid, lo)
        hi = torch.where(pos, hi, mid)
    return 0.5 * (lo + hi)


def _bisect_nu_softplus(
    Q: torch.Tensor, mask: torch.Tensor, lam: torch.Tensor, beta: float, tau: float, iters: int = 60
) -> torch.Tensor:
    """Solve sum_a lam_a * tau*softplus((Q_a-nu)/tau) = 2*beta for nu."""
    Qm = torch.where(mask, Q, torch.full_like(Q, NEG))
    q_max = Qm.max(dim=-1).values
    maskf = mask.float()

    def g(nu: torch.Tensor) -> torch.Tensor:
        arg = (Q - nu.unsqueeze(-1)) / tau
        pos = tau * torch.logaddexp(torch.zeros_like(arg), arg) * maskf
        return (lam * pos).sum(-1) - 2.0 * beta

    lam_sum = lam.sum(-1).clamp(min=EPS)
    excess = torch.log((lam_sum * tau / (2.0 * beta)).clamp(min=1.0)) * tau
    lo = _nu_all_active(Q, mask, lam, beta) - 1.0
    hi = q_max + excess + 1.0
    return _bisect_decreasing(g, lo, hi, iters=iters)


def softplus_forward(
    Q: torch.Tensor, mask: torch.Tensor, beta: float, tau: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Softplus-smoothed sparse head. tau -> 0 recovers sparsemax."""
    mask = mask.bool()
    lam = _lam_from_mask(mask)
    nu = _bisect_nu_softplus(Q, mask, lam, beta, tau)
    arg = (Q - nu.unsqueeze(-1)) / tau
    pos = tau * torch.logaddexp(torch.zeros_like(arg), arg) * mask.float()
    mass = lam * pos
    probs = mass / mass.sum(-1, keepdim=True).clamp(min=EPS)
    V = nu + beta * lam.sum(-1) + (lam * pos.pow(2)).sum(-1) / (4.0 * beta)
    support = (probs > 1e-6).float().sum(-1)
    return probs, nu, V, support


def compute_policy(
    Q: torch.Tensor,
    mask: torch.Tensor,
    beta: float,
    head: str,
    tau: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (train_probs, V, support, rollout_probs) for the softplus head."""
    if head != "softplus":
        raise ValueError(f"Bag GFSparseNet only supports head='softplus', got {head!r}")
    probs, _nu, V, supp = softplus_forward(Q, mask, beta, tau)
    return probs, V, supp, probs
