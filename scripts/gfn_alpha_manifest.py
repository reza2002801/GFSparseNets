"""Reward-sharpened GFN: log target = alpha * log R(x); eval on raw R(x)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from method_registry import METHOD_GFN  # noqa: E402
from common_defaults import (  # noqa: E402
    BAG_BATCH_SIZE,
    BAG_BETA,
    BAG_EPSILON,
    BAG_LR,
    BAG_N_STEPS,
    GFN_REWARD_ALPHA_GRID,
    HYPERGRID_BETA,
    HYPERGRID_EPSILON,
    HYPERGRID_N_STEPS,
    MAIN_SEEDS_ALL,
    side_for_dim,
)

DIMS: Tuple[int, ...] = (2, 3, 4, 5, 6)


@dataclass(frozen=True)
class HyperGridJob:
    seed: int
    dim: int
    reward_alpha: float

    @property
    def side(self) -> int:
        return side_for_dim(self.dim, literature=False)

    @property
    def name(self) -> str:
        a = self.reward_alpha
        a_tag = f"a{int(a)}" if float(a).is_integer() else f"a{a:g}"
        return "_".join([
            METHOD_GFN,
            f"d{self.dim}",
            f"h{self.side}",
            f"s{self.seed}",
            f"b{HYPERGRID_BETA:g}",
            "linR0",
            f"eps{HYPERGRID_EPSILON:g}",
            f"n{HYPERGRID_N_STEPS}",
            a_tag,
        ])


@dataclass(frozen=True)
class BagJob:
    seed: int
    reward_alpha: float

    @property
    def name(self) -> str:
        a = self.reward_alpha
        a_tag = f"a{int(a)}" if float(a).is_integer() else f"a{a:g}"
        return "_".join([
            METHOD_GFN,
            f"s{self.seed}",
            f"b{BAG_BETA:g}",
            "linR0",
            f"eps{BAG_EPSILON:g}",
            f"lr{BAG_LR:g}",
            f"n{BAG_N_STEPS}",
            a_tag,
        ])


def build_hypergrid_manifest(
    alphas: Tuple[float, ...] = GFN_REWARD_ALPHA_GRID,
    seeds: Tuple[int, ...] = MAIN_SEEDS_ALL,
) -> List[HyperGridJob]:
    return [
        HyperGridJob(seed=s, dim=d, reward_alpha=a)
        for a in alphas
        for d in DIMS
        for s in seeds
    ]


def build_bag_manifest(
    alphas: Tuple[float, ...] = GFN_REWARD_ALPHA_GRID,
    seeds: Tuple[int, ...] = MAIN_SEEDS_ALL,
) -> List[BagJob]:
    return [
        BagJob(seed=s, reward_alpha=a)
        for a in alphas
        for s in seeds
    ]


if __name__ == "__main__":
    hg = build_hypergrid_manifest()
    bag = build_bag_manifest()
    print(f"HyperGrid alpha jobs: {len(hg)}")
    print(f"Bag alpha jobs: {len(bag)}")
    print(f"  example HG: {hg[0].name}")
    print(f"  example Bag: {bag[0].name}")
