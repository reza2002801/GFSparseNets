#!/usr/bin/env python3
"""Run one GFSparseNet (full traj) fixed-tau Bag job."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common_defaults import BAG_BATCH_SIZE, BAG_N_STEPS  # noqa: E402
from scripts.tau_sweep_fulltraj_manifest import build_bag_fulltraj_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--n-steps", type=int, default=BAG_N_STEPS)
    ap.add_argument("--batch-size", type=int, default=BAG_BATCH_SIZE)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest = build_bag_fulltraj_manifest(n_steps=args.n_steps, batch_size=args.batch_size)
    if not 0 <= args.task_id < len(manifest):
        raise SystemExit(
            f"task-id {args.task_id} out of range (manifest has {len(manifest)} jobs)"
        )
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

    argv = [
        "run_bag.py",
        "--method", job.method,
        "--out-dir", str(out_dir),
        "--seed", str(job.seed),
        "--n-steps", str(job.n_steps),
        "--batch-size", str(job.batch_size),
        "--device", "cpu",
        "--print-every", "500",
        "--beta-reg", str(job.beta_reg),
        "--residual-beta", str(job.residual_beta),
        "--tau", str(job.tau),
        "--epsilon", str(job.epsilon),
        "--lr", str(job.lr),
        "--use-linear-reward",
        "--tag", "tau_sweep_fulltraj",
    ]
    print(f"[task {args.task_id}] {job.name}", flush=True)
    if args.dry_run:
        return

    from run_bag import main as run_main

    sys.argv = argv
    run_main()


if __name__ == "__main__":
    main()
