#!/usr/bin/env python3
"""Run one reward-sharpened GFN Bag job."""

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
from method_registry import METHOD_GFN  # noqa: E402
from scripts.gfn_alpha_manifest import build_bag_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--n-steps", type=int, default=BAG_N_STEPS)
    ap.add_argument("--batch-size", type=int, default=BAG_BATCH_SIZE)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest = build_bag_manifest()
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

    argv = [
        "run_bag.py",
        "--method", METHOD_GFN,
        "--out-dir", str(out_dir),
        "--seed", str(job.seed),
        "--n-steps", str(args.n_steps),
        "--batch-size", str(args.batch_size),
        "--device", "cpu",
        "--print-every", "500",
        "--no-use-linear-reward",
        "--epsilon", "0.10",
        "--lr", "1e-4",
        "--reward-alpha", str(job.reward_alpha),
        "--tag", "gfn_alpha",
    ]

    print(f"[task {args.task_id}] {job.name}", flush=True)
    if args.dry_run:
        print("  " + " ".join(argv[1:]), flush=True)
        return

    from run_bag import main as run_main

    sys.argv = argv
    run_main()


if __name__ == "__main__":
    main()
