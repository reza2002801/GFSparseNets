"""Central paths for paper reproduction (override via environment variables).

Defaults are portable: repo-local ``third_party/`` and the active Python
interpreter. For a personal cluster layout, copy ``env_local.sh.example`` to
``env_local.sh`` (gitignored) and export the overrides there.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("PAPER_ROOT", Path(__file__).resolve().parent)).resolve()

THIRD_PARTY = ROOT / "third_party"
GFNX_ROOT = Path(os.environ.get("GFNX_ROOT", THIRD_PARTY / "gfnx")).resolve()
GFNX_VENDOR = Path(os.environ.get("GFNX_VENDOR", GFNX_ROOT / "baselines")).resolve()
GFNX_SRC = Path(os.environ.get("GFNX_SRC", GFNX_ROOT / "src")).resolve()
BAG_VENDOR = Path(os.environ.get("BAG_VENDOR", THIRD_PARTY / "maxwshen_gflownet")).resolve()


def _python_from_env(var: str) -> Path:
    override = os.environ.get(var)
    if override:
        return Path(override)
    # Prefer the interpreter that launched this process (venv / conda activated).
    return Path(sys.executable)


PY_HYPERGRID = _python_from_env("GFNX_PYTHON")
PY_BAG = _python_from_env("GFN_BAG_PYTHON")

# Convenience: if a named binary was requested via PATH-style override.
if not PY_HYPERGRID.exists():
    which = shutil.which(str(PY_HYPERGRID))
    if which:
        PY_HYPERGRID = Path(which)
if not PY_BAG.exists():
    which = shutil.which(str(PY_BAG))
    if which:
        PY_BAG = Path(which)

RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
FIGURES = ROOT / "figures"

PAPER_HG = RESULTS / "paper" / "hypergrid"
PAPER_BAG = RESULTS / "paper" / "bag"
HG_GFN_ALPHA = RESULTS / "hypergrid_gfn_alpha"
BAG_GFN_ALPHA = RESULTS / "bag_gfn_alpha"
HG_TAU = RESULTS / "hypergrid_tau_sweep"
BAG_TAU = RESULTS / "bag_tau_sweep"


def hypergrid_pythonpath(extra: list[str] | None = None) -> str:
    """PYTHONPATH for HyperGrid runners (repo + gfnx src + gfnx baselines)."""
    parts = [str(ROOT), str(GFNX_SRC), str(GFNX_VENDOR)]
    if extra:
        parts.extend(extra)
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    return os.pathsep.join(parts)


def require_vendors() -> None:
    """Raise a clear error if third-party checkouts are missing."""
    missing = []
    if not (GFNX_SRC / "gfnx").is_dir():
        missing.append(f"gfnx sources at {GFNX_SRC} (run scripts/setup_vendors.sh)")
    if not GFNX_VENDOR.is_dir():
        missing.append(f"gfnx baselines at {GFNX_VENDOR} (run scripts/setup_vendors.sh)")
    if not (BAG_VENDOR / "gflownet").is_dir():
        missing.append(f"maxwshen/gflownet at {BAG_VENDOR} (run scripts/setup_vendors.sh)")
    if missing:
        raise SystemExit(
            "Missing vendored dependencies:\n  - "
            + "\n  - ".join(missing)
            + "\nSee README.md (Setup)."
        )
