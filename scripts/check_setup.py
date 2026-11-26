#!/usr/bin/env python3
"""Verify vendors and imports for HyperGrid / Bag reproduction."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paths import BAG_VENDOR, GFNX_SRC, GFNX_VENDOR, PY_BAG, PY_HYPERGRID, ROOT as PAPER_ROOT


def ok(msg: str) -> None:
    print(f"[ok] {msg}")


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")
    raise SystemExit(1)


def main() -> None:
    print(f"PAPER_ROOT={PAPER_ROOT}")
    print(f"GFNX_PYTHON={PY_HYPERGRID}")
    print(f"GFN_BAG_PYTHON={PY_BAG}")
    print(f"GFNX_SRC={GFNX_SRC}")
    print(f"GFNX_VENDOR={GFNX_VENDOR}")
    print(f"BAG_VENDOR={BAG_VENDOR}")

    if not (GFNX_SRC / "gfnx").is_dir():
        fail(f"missing gfnx package under {GFNX_SRC} — run scripts/setup_vendors.sh")
    ok("gfnx sources present")
    if not GFNX_VENDOR.is_dir():
        fail(f"missing gfnx baselines under {GFNX_VENDOR}")
    ok("gfnx baselines present")
    if not (BAG_VENDOR / "gflownet").is_dir():
        fail(f"missing maxwshen/gflownet under {BAG_VENDOR}")
    ok("Bag vendor present")

    for mod in ("jax", "equinox", "hydra", "optax", "gfnx"):
        try:
            importlib.import_module(mod)
            ok(f"import {mod}")
        except Exception as exc:  # noqa: BLE001
            fail(f"import {mod}: {exc} (pip install -r requirements-hypergrid.txt && pip install -e third_party/gfnx[baselines])")

    print()
    print("HyperGrid stack looks ready.")
    print("For Bag, activate the Bag Python and: python -c 'import torch; import gflownet'")
    print("(run_bag.py adds BAG_VENDOR to sys.path automatically)")


if __name__ == "__main__":
    main()
