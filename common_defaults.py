"""Shared HyperGrid and Bag defaults for paper reproduction."""

from __future__ import annotations

# HyperGrid
HYPERGRID_BETA = 0.1
HYPERGRID_TAU = 0.3
HYPERGRID_EPSILON = 0.1
HYPERGRID_HIDDEN = 128
HYPERGRID_SIDE = 8
HYPERGRID_N_STEPS = 62_500
HYPERGRID_NUM_ENVS = 16
HYPERGRID_LR = 1e-3

# Bag
BAG_BETA = 0.3
BAG_TAU = 0.3
BAG_EPSILON = 0.10
BAG_N_STEPS = 40_000
BAG_BATCH_SIZE = 16
BAG_LR = 1e-4

# Main comparison seeds
MAIN_SEEDS_COMPLETED: tuple[int, ...] = (0, 1, 2)
MAIN_SEEDS_EXTENDED: tuple[int, ...] = (3, 4)
MAIN_SEEDS_ALL: tuple[int, ...] = (0, 1, 2, 3, 4)

# Reward-sharpened GFN appendix: train on alpha * log R(x), eval on raw R(x).
GFN_REWARD_ALPHA_GRID: tuple[float, ...] = (2.0, 4.0)


def couple_betas(
    beta_reg: float | None,
    residual_beta: float | None,
    default: float,
) -> tuple[float, float]:
    breg = default if beta_reg is None else float(beta_reg)
    rbeta = default if residual_beta is None else float(residual_beta)
    return breg, rbeta


def side_for_dim(dim: int, side: int | None = None, *, literature: bool = False) -> int:
    if side is not None:
        return side
    if literature:
        return 20 if dim <= 4 else 8
    return HYPERGRID_SIDE
