"""Paper main comparison: GFN vs GFSparseNet on HyperGrid and Bag.

Seeds: 0-4. HyperGrid dims: 2-6.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from method_registry import (  # noqa: E402
    MAIN_COMPARISON_METHODS,
    METHOD_GFN,
    METHOD_GFSN,
    is_gfn_method,
)
from common_defaults import (  # noqa: E402
    BAG_BATCH_SIZE,
    BAG_BETA,
    BAG_EPSILON,
    BAG_LR,
    BAG_N_STEPS,
    BAG_TAU,
    HYPERGRID_BETA,
    HYPERGRID_EPSILON,
    HYPERGRID_HIDDEN,
    HYPERGRID_N_STEPS,
    HYPERGRID_TAU,
    MAIN_SEEDS_ALL,
    side_for_dim,
)

Benchmark = Literal["hypergrid", "bag"]
DIMS: Tuple[int, ...] = (2, 3, 4, 5, 6)


@dataclass(frozen=True)
class PaperJob:
    benchmark: Benchmark
    method: str
    seed: int
    dim: int | None = None
    train_backward: bool | None = None  # HyperGrid GFN only: None = gfnx default

    @property
    def use_linear_reward(self) -> bool:
        return not is_gfn_method(self.method)

    @property
    def side(self) -> int | None:
        if self.benchmark != "hypergrid" or self.dim is None:
            return None
        return side_for_dim(self.dim, literature=False)

    @property
    def name(self) -> str:
        if self.benchmark == "hypergrid":
            assert self.dim is not None and self.side is not None
            bits = [
                self.method,
                f"d{self.dim}",
                f"h{self.side}",
                f"s{self.seed}",
                f"b{HYPERGRID_BETA:g}",
                f"linR{int(self.use_linear_reward)}",
            ]
            if self.method == METHOD_GFSN:
                bits.append(f"t{HYPERGRID_TAU:g}")
            bits += [f"eps{HYPERGRID_EPSILON:g}", f"n{HYPERGRID_N_STEPS}"]
            if self.method == METHOD_GFN and self.train_backward is False:
                bits.append("fixPb")
            return "_".join(bits)

        bits = [
            self.method,
            f"s{self.seed}",
            f"b{BAG_BETA:g}",
            f"linR{int(self.use_linear_reward)}",
        ]
        if self.method == METHOD_GFSN:
            bits.append(f"t{BAG_TAU:g}")
        bits += [f"eps{BAG_EPSILON:g}", f"lr{BAG_LR:g}", f"n{BAG_N_STEPS}"]
        return "_".join(bits)


def build_hypergrid_manifest(
    seeds: Tuple[int, ...] = MAIN_SEEDS_ALL,
    methods: Tuple[str, ...] = MAIN_COMPARISON_METHODS,
    *,
    gfn_fixed_pb: bool = False,
) -> List[PaperJob]:
    jobs: List[PaperJob] = []
    for d in DIMS:
        for m in methods:
            for s in seeds:
                gfn_pb = False if (gfn_fixed_pb and m == METHOD_GFN) else None
                jobs.append(
                    PaperJob("hypergrid", m, s, dim=d, train_backward=gfn_pb)
                )
    return jobs


def build_bag_manifest(
    seeds: Tuple[int, ...] = MAIN_SEEDS_ALL,
    methods: Tuple[str, ...] = MAIN_COMPARISON_METHODS,
) -> List[PaperJob]:
    return [
        PaperJob("bag", m, s)
        for m in methods
        for s in seeds
    ]


def build_manifest(
    benchmark: Benchmark,
    *,
    gfn_fixed_pb: bool = False,
) -> List[PaperJob]:
    if benchmark == "hypergrid":
        return build_hypergrid_manifest(gfn_fixed_pb=gfn_fixed_pb)
    return build_bag_manifest()


if __name__ == "__main__":
    for b in ("hypergrid", "bag"):
        m = build_manifest(b)
        print(f"{b}: {len(m)} jobs")
        print(f"  example: {m[0].name}")
