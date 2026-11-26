#!/usr/bin/env python3
"""Run one paper main-comparison job (HyperGrid or Bag)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common_defaults import (  # noqa: E402
    HYPERGRID_HIDDEN,
    HYPERGRID_N_STEPS,
)
from scripts.paper_manifest import Benchmark, build_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=("hypergrid", "bag"), required=True)
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--gfn-fixed-pb", action="store_true",
                    help="HyperGrid GFN: use --no-train-backward (fixed uniform P_B)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    benchmark: Benchmark = args.benchmark
    manifest = build_manifest(benchmark, gfn_fixed_pb=args.gfn_fixed_pb)
    if not 0 <= args.task_id < len(manifest):
        raise SystemExit(f"task-id {args.task_id} out of range ({len(manifest)} jobs)")
    job = manifest[args.task_id]
    out_dir = args.out_root / job.name
    summary = out_dir / "summary.json"
    if args.resume and summary.exists():
        try:
            if json.loads(summary.read_text()).get("status") == "ok":
                print(f"[skip] {job.name} already complete", flush=True)
                return
        except json.JSONDecodeError:
            pass

    print(f"[{benchmark} task {args.task_id}] {job.name}", flush=True)

    if benchmark == "hypergrid":
        argv = [
            "run_hypergrid.py",
            "--method", job.method,
            "--out-dir", str(out_dir),
            "--seed", str(job.seed),
            "--dim", str(job.dim),
            "--side", str(job.side),
            "--n-steps", str(HYPERGRID_N_STEPS),
            "--reward", "easy",
            "--beta-reg", "0.1",
            "--residual-beta", "0.1",
            "--tau", "0.3",
            "--epsilon", "0.1",
            "--hidden-size", str(HYPERGRID_HIDDEN),
            "--eval-each", "500",
            "--tag", "paper",
        ]
        if job.use_linear_reward:
            argv.append("--use-linear-reward")
        else:
            argv.append("--no-use-linear-reward")
        if job.train_backward is False:
            argv.append("--no-train-backward")
        from run_hypergrid import main as run_main
    else:
        argv = [
            "run_bag.py",
            "--method", job.method,
            "--out-dir", str(out_dir),
            "--seed", str(job.seed),
            "--n-steps", "40000",
            "--batch-size", "16",
            "--epsilon", "0.10",
            "--beta-reg", "0.3",
            "--residual-beta", "0.3",
            "--tau", "0.3",
            "--tag", "paper",
        ]
        if job.use_linear_reward:
            argv.append("--use-linear-reward")
        else:
            argv.append("--no-use-linear-reward")
        from run_bag import main as run_main

    if args.dry_run:
        print("  " + " ".join(argv), flush=True)
        return

    sys.argv = argv
    run_main()


if __name__ == "__main__":
    main()
