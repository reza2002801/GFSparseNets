#!/usr/bin/env python3
"""Compare results/repro_match runs to paper seed-0 numbers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "repro_match"

# Seed-0 targets as reported in the paper.
TARGETS = {
    "hg_gfsn_d2_s0": {
        "label": "HyperGrid GFSN d=2",
        "expected_return": 2.501000,
        "mass_on_modes": 1.000000,
        "mode_coverage_exact": 1.0,
        "tol": {"expected_return": 0.02, "mass_on_modes": 0.02, "mode_coverage_exact": 0.02},
    },
    "hg_gfn_d2_s0": {
        "label": "HyperGrid GFN d=2",
        "expected_return": 1.745904,
        "mass_on_modes": 0.623199,
        "mode_coverage_exact": 1.0,
        "tol": {"expected_return": 0.05, "mass_on_modes": 0.05, "mode_coverage_exact": 0.02},
    },
    "bag_gfsn_s0": {
        "label": "Bag GFSN",
        "reward_mean": 30.0,
        "frac_mode": 1.0,
        "tol": {"reward_mean": 0.15, "frac_mode": 0.02},
    },
    "bag_gfn_s0": {
        "label": "Bag GFN",
        "reward_mean": 23.3302,
        "frac_mode": 0.6765,
        "tol": {"reward_mean": 2.5, "frac_mode": 0.15},
    },
}


def load_metrics(run: str) -> dict | None:
    s = OUT / run / "summary.json"
    if not s.exists():
        return None
    j = json.loads(s.read_text())
    if j.get("status") != "ok":
        return {"_status": j.get("status"), "_error": j.get("traceback", "")[:200]}
    met = j.get("metrics", {})
    if run.startswith("bag_"):
        f = met.get("final", {})
        return {
            "reward_mean": float(f["reward_mean"]),
            "frac_mode": float(f["frac_mode"]),
            "num_distinct_modes_found": float(f["num_distinct_modes_found"]),
        }
    return {
        "expected_return": float(met["expected_return"]),
        "mass_on_modes": float(met["mass_on_modes"]),
        "mode_coverage_exact": float(met["mode_coverage_exact"]),
    }


def main() -> int:
    print("Retrain-vs-paper check (seed 0, current trainers)\n")
    pending = failed = diffs = matches = 0
    for run, spec in TARGETS.items():
        met = load_metrics(run)
        print(f"=== {spec['label']} ({run}) ===")
        if met is None:
            print("  PENDING (no summary.json yet)")
            pending += 1
            continue
        if "_status" in met:
            print(f"  FAILED status={met['_status']}")
            failed += 1
            continue
        ok_all = True
        for k, target in spec.items():
            if k in ("label", "tol"):
                continue
            got = met[k]
            tol = spec["tol"][k]
            ok = abs(got - target) <= tol
            ok_all = ok_all and ok
            print(f"  {k}: got={got:.4f}  target≈{target:.4f}  tol={tol}  {'MATCH' if ok else 'DIFF'}")
        if ok_all:
            matches += 1
            print("  => MATCH")
        else:
            diffs += 1
            print("  => DIFF")
        print()
    print(f"summary: match={matches} diff={diffs} pending={pending} failed={failed}")
    if pending or failed:
        return 2
    return 0 if diffs == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
