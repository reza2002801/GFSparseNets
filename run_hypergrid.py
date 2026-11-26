#!/usr/bin/env python3
"""HyperGrid runner: GFN baseline and GFSparseNet (gfnx)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from common_defaults import (
    HYPERGRID_BETA,
    HYPERGRID_EPSILON,
    HYPERGRID_N_STEPS,
    HYPERGRID_NUM_ENVS,
    couple_betas,
    side_for_dim,
)
from method_registry import METHOD_GFN, METHOD_GFSN, expand_method_choices, normalize_method
from paths import GFNX_VENDOR, PY_HYPERGRID, hypergrid_pythonpath, require_vendors

HERE = Path(__file__).resolve().parent
ROOT = HERE
GFNX_TS = HERE / "hypergrid"

PAPER_METHODS = (METHOD_GFN, METHOD_GFSN)
LIBRARY = {METHOD_GFN: GFNX_TS / "gfn_hypergrid.py"}
GFSN_SCRIPT = GFNX_TS / "gfsn_hypergrid.py"

PY = str(PY_HYPERGRID)


def build_overrides(args) -> list[str]:
    side = side_for_dim(args.dim, args.side, literature=args.literature_side)
    beta_reg, residual_beta = couple_betas(args.beta_reg, args.residual_beta, args.beta)
    ov = [
        f"seed={args.seed}",
        f"num_train_steps={args.n_steps}",
        f"num_envs={args.num_envs}",
        f"environment.dim={args.dim}",
        f"environment.side={side}",
        f"environment.reward={args.reward}",
        f"logging.log_dir={args.out_dir}",
        f"logging.checkpoint_dir={args.out_dir}/ckpt",
        f"logging.use_writer=false",
        f"logging.eval_each={args.eval_each}",
        f"logging.track_each={args.track_each}",
        f"logging.tqdm_print_rate={args.tqdm_print_rate}",
        f"hydra.run.dir={args.out_dir}/hydra",
        f"hydra.job.chdir=false",
    ]
    if args.hidden_size is not None:
        ov.append(f"network.hidden_size={args.hidden_size}")

    if args.method == METHOD_GFN:
        if args.epsilon > 0:
            ov += [
                f"agent.start_eps={args.epsilon}",
                f"agent.end_eps={args.epsilon}",
                f"agent.exploration_steps=0",
            ]
        ov.append(f"agent.learning_rate={args.lr}")
        ov.append(f"agent.logZ_learning_rate={args.logz_lr}")
        if args.train_backward is not None:
            ov.append(f"agent.train_backward={'true' if args.train_backward else 'false'}")
        if args.reward_alpha is not None and args.reward_alpha != 1.0:
            ov.append(f"agent.reward_alpha={args.reward_alpha}")
    else:
        ov += [
            f"agent.method={args.method}",
            f"agent.beta_reg={beta_reg}",
            f"agent.residual_beta={residual_beta}",
            f"agent.use_linear_reward={'true' if args.use_linear_reward else 'false'}",
            f"agent.tau={args.tau}",
            f"agent.start_eps={args.epsilon}",
            f"agent.end_eps={args.epsilon}",
            f"agent.exploration_steps=0",
            f"agent.learning_rate={args.lr}",
        ]
    return ov


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=expand_method_choices(PAPER_METHODS), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dim", type=int, default=4)
    p.add_argument("--side", type=int, default=None)
    p.add_argument("--literature-side", action="store_true")
    p.add_argument("--reward", choices=["easy", "hard"], default="easy")
    p.add_argument("--n-steps", type=int, default=HYPERGRID_N_STEPS)
    p.add_argument("--num-envs", type=int, default=HYPERGRID_NUM_ENVS)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--logz-lr", type=float, default=0.1)
    p.add_argument("--train-backward", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--reward-alpha", type=float, default=1.0)
    p.add_argument("--epsilon", type=float, default=HYPERGRID_EPSILON)
    p.add_argument("--beta", type=float, default=HYPERGRID_BETA)
    p.add_argument("--beta-reg", type=float, default=None)
    p.add_argument("--residual-beta", type=float, default=None)
    p.add_argument("--use-linear-reward", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tau", type=float, default=0.3)
    p.add_argument("--eval-each", type=int, default=500)
    p.add_argument("--track-each", type=int, default=50)
    p.add_argument("--tqdm-print-rate", type=int, default=20)
    p.add_argument("--tag", default="")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.method = normalize_method(args.method)
    if args.method not in PAPER_METHODS:
        raise SystemExit(f"unknown method {args.method!r}")

    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        require_vendors()
    script = LIBRARY.get(args.method, GFSN_SCRIPT)
    overrides = build_overrides(args)
    beta_reg, residual_beta = couple_betas(args.beta_reg, args.residual_beta, args.beta)

    env = os.environ.copy()
    env["PYTHONPATH"] = hypergrid_pythonpath([str(GFNX_TS.parent)])
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    cmd = [PY, str(script), *overrides]
    print(" ".join(cmd), flush=True)
    if args.dry_run:
        return

    (args.out_dir / "run_meta.json").write_text(
        __import__("json").dumps(
            {
                "method": args.method,
                "tag": args.tag,
                "dim": args.dim,
                "side": side_for_dim(args.dim, args.side, literature=args.literature_side),
                "seed": args.seed,
                "n_steps": args.n_steps,
                "epsilon": args.epsilon,
                "beta_reg": beta_reg,
                "residual_beta": residual_beta,
                "use_linear_reward": args.use_linear_reward,
                "tau": args.tau,
                "hidden_size": args.hidden_size,
                "reward_alpha": args.reward_alpha,
                "train_backward": args.train_backward,
                "cmd": cmd,
            },
            indent=2,
        )
    )

    proc = subprocess.run(cmd, cwd=str(GFNX_TS), env=env)
    if proc.returncode != 0:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
