"""Fixed-tau sweep for GFSparseNet (full trajectory, METHOD_GFSN only)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from method_registry import METHOD_GFSN  # noqa: E402
from common_defaults import (  # noqa: E402
    BAG_BATCH_SIZE,
    BAG_BETA,
    BAG_EPSILON,
    BAG_LR,
    BAG_N_STEPS,
    HYPERGRID_BETA,
    HYPERGRID_EPSILON,
    HYPERGRID_HIDDEN,
    HYPERGRID_N_STEPS,
    side_for_dim,
)

TAU_VALUES: Tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
SEEDS: Tuple[int, ...] = (0, 1, 2)
HG_DIMS: Tuple[int, ...] = (2, 3, 4, 5, 6)
SWEEP_METHOD = METHOD_GFSN


@dataclass(frozen=True)
class HyperGridJob:
    method: str
    tau: float
    dim: int
    seed: int
    side: int
    beta_reg: float = HYPERGRID_BETA
    residual_beta: float = HYPERGRID_BETA
    epsilon: float = HYPERGRID_EPSILON
    n_steps: int = HYPERGRID_N_STEPS
    hidden_size: int = HYPERGRID_HIDDEN
    use_linear_reward: bool = True
    reward: str = "easy"

    @property
    def name(self) -> str:
        return (
            f"{self.method}_d{self.dim}_h{self.side}_s{self.seed}"
            f"_b{self.beta_reg:g}_linR1_t{self.tau:g}_eps{self.epsilon:g}_n{self.n_steps}"
        )


@dataclass(frozen=True)
class BagJob:
    method: str
    tau: float
    seed: int
    beta_reg: float = BAG_BETA
    residual_beta: float = BAG_BETA
    epsilon: float = BAG_EPSILON
    n_steps: int = BAG_N_STEPS
    batch_size: int = BAG_BATCH_SIZE
    lr: float = BAG_LR
    use_linear_reward: bool = True

    @property
    def name(self) -> str:
        return (
            f"{self.method}_s{self.seed}_b{self.beta_reg:g}_linR1_t{self.tau:g}"
            f"_eps{self.epsilon:g}_lr{self.lr:g}_n{self.n_steps}"
        )


def build_hypergrid_fulltraj_manifest(
    taus: Tuple[float, ...] = TAU_VALUES,
    dims: Tuple[int, ...] = HG_DIMS,
    seeds: Tuple[int, ...] = SEEDS,
    n_steps: int = HYPERGRID_N_STEPS,
) -> List[HyperGridJob]:
    jobs: List[HyperGridJob] = []
    for tau in taus:
        for dim in dims:
            side = side_for_dim(dim, literature=False)
            for seed in seeds:
                jobs.append(
                    HyperGridJob(
                        method=SWEEP_METHOD,
                        tau=tau,
                        dim=dim,
                        seed=seed,
                        side=side,
                        n_steps=n_steps,
                    )
                )
    return jobs


def build_bag_fulltraj_manifest(
    taus: Tuple[float, ...] = TAU_VALUES,
    seeds: Tuple[int, ...] = SEEDS,
    n_steps: int = BAG_N_STEPS,
    batch_size: int = BAG_BATCH_SIZE,
) -> List[BagJob]:
    jobs: List[BagJob] = []
    for tau in taus:
        for seed in seeds:
            jobs.append(
                BagJob(
                    method=SWEEP_METHOD,
                    tau=tau,
                    seed=seed,
                    n_steps=n_steps,
                    batch_size=batch_size,
                )
            )
    return jobs


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["hypergrid", "bag"], required=True)
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--list-missing", type=Path, help="results root; print incomplete task ids")
    args = ap.parse_args()

    manifest = (
        build_hypergrid_fulltraj_manifest()
        if args.benchmark == "hypergrid"
        else build_bag_fulltraj_manifest()
    )

    if args.list_missing:
        import json

        missing = []
        for i, job in enumerate(manifest):
            s = args.list_missing / job.name / "summary.json"
            ok = s.exists() and json.loads(s.read_text()).get("status") == "ok"
            if not ok:
                missing.append(i)
        print(" ".join(str(i) for i in missing))
        print(f"# {len(manifest) - len(missing)}/{len(manifest)} complete", file=sys.stderr)
    elif args.count_only:
        print(len(manifest))
    else:
        print(f"{len(manifest)} jobs, method={SWEEP_METHOD}, taus={TAU_VALUES}")
        for i, j in enumerate(manifest[:5]):
            print(f"  [{i}] {j.name}")
