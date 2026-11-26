"""Shared JSON/CSV metrics I/O for hypergrid runs (GFN + GFSparseNet)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

import jax.numpy as jnp
import numpy as np


def expected_return_and_pmode(
    exact_dist: np.ndarray,
    reward_grid: np.ndarray,
    mode_tol: float = 1e-12,
) -> Dict[str, float]:
    """E[R] and P(mode) from a terminal distribution over the grid."""
    p = np.asarray(exact_dist, dtype=np.float64).ravel()
    r = np.asarray(reward_grid, dtype=np.float64).ravel()
    if p.size != r.size:
        raise ValueError(f"dist size {p.size} != reward size {r.size}")
    p = p / max(p.sum(), 1e-300)
    er = float((p * r).sum())
    r_max = float(r.max())
    mode_mask = np.abs(r - r_max) < mode_tol
    pmode = float(p[mode_mask].sum())
    n_modes = int(mode_mask.sum())
    modes_with_mass = int(((p > 1e-8) & mode_mask).sum())
    p_pos = p[p > 1e-12]
    entropy = float(-(p_pos * np.log(p_pos)).sum())
    return {
        "expected_return": er,
        "mass_on_modes": pmode,
        "n_modes": n_modes,
        "modes_with_mass": modes_with_mass,
        "mode_coverage_exact": modes_with_mass / max(n_modes, 1),
        "terminal_entropy": entropy,
        "r_max": r_max,
    }


def reward_grid_numpy(env, env_params) -> np.ndarray:
    """Materialize R(s) on every terminal coordinate of an enumerable hypergrid."""
    return np.asarray(env._get_states_rewards(env_params))


def append_curve(path: Path, step: int, metrics: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row: Dict[str, Any] = {"step": int(step)}
    for k, v in metrics.items():
        if isinstance(v, (float, int, np.floating, np.integer, bool)):
            row[k] = float(v) if not isinstance(v, bool) else v
        elif hasattr(v, "item"):
            try:
                row[k] = float(np.asarray(v).item())
            except Exception:
                continue
        else:
            continue
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def write_summary(path: Path, summary: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.floating, jnp.ndarray)):
            try:
                return float(np.asarray(o).item())
            except Exception:
                return str(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    path.write_text(json.dumps(summary, indent=2, default=_default))


def load_curves(path: Path) -> List[Dict[str, float]]:
    if not path.exists():
        return []
    rows: List[Dict[str, float]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def finalize_run(
    out_dir: Path,
    *,
    method: str,
    cfg,
    env,
    env_params,
    eval_info: Mapping[str, Any],
    metrics_state=None,
    extra: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Write summary.json with TV/KL plus E[R] / P(mode) when exact dist is available."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics: Dict[str, Any] = {}
    for k, v in (eval_info or {}).items():
        key = k.split("/", 1)[-1] if isinstance(k, str) else str(k)
        if "2d_marginal" in key:
            continue
        try:
            metrics[key] = float(np.asarray(v).item())
        except Exception:
            continue

    # Prefer exact terminal distribution when the multi-metrics state carries one
    try:
        exact_state = None
        if metrics_state is not None and hasattr(metrics_state, "states"):
            exact_state = metrics_state.states.get("exact_dist")
        if exact_state is not None and hasattr(exact_state, "exact_distribution"):
            rewards = reward_grid_numpy(env, env_params)
            metrics.update(
                expected_return_and_pmode(
                    np.asarray(exact_state.exact_distribution),
                    rewards,
                )
            )
        elif hasattr(metrics_state, "exact_distribution"):
            rewards = reward_grid_numpy(env, env_params)
            metrics.update(
                expected_return_and_pmode(
                    np.asarray(metrics_state.exact_distribution),
                    rewards,
                )
            )
    except Exception as exc:
        metrics["er_pmode_error"] = f"{type(exc).__name__}: {exc}"

    summary: Dict[str, Any] = {
        "method": method,
        "seed": int(cfg.seed),
        "dim": int(cfg.environment.dim),
        "side": int(cfg.environment.side),
        "reward": str(cfg.environment.reward),
        "n_steps": int(cfg.num_train_steps),
        "num_envs": int(cfg.num_envs),
        "metrics": metrics,
        "status": "ok",
    }
    if extra:
        summary.update(extra)
    write_summary(out_dir / "summary.json", summary)
    return summary
