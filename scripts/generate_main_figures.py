#!/usr/bin/env python3
"""Regenerate main-paper figures from paper + alpha sweeps.

HyperGrid GFN prefers fixed uniform P_B when GFN_FIXED_PB=1.
Also plots reward-sharpened GFN with alpha in {2,4}.
"""

from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from method_registry import (  # noqa: E402
    ALPHA_COMPARISON_METHODS,
    METHOD_GFN,
    METHOD_GFN_ALPHA_2,
    METHOD_GFN_ALPHA_4,
    METHOD_GFSN,
    PAPER_LABELS_GFN_ALPHA,
    normalize_method,
)

RES = ROOT / "results"
FIG = ROOT / "figures"

FIGURE_METHODS = set(ALPHA_COMPARISON_METHODS)
MAX_SEED = 4
FIGURE_LABELS = dict(PAPER_LABELS_GFN_ALPHA)
COL = {
    METHOD_GFN: "#4C72B0",
    METHOD_GFN_ALPHA_2: "#55A868",
    METHOD_GFN_ALPHA_4: "#8172B3",
    METHOD_GFSN: "#C44E52",
}
# Main-paper figures: GFN vs GFSparseNet (alpha lives in appendix tables).
HG_ORDER = [METHOD_GFN, METHOD_GFSN]
BAG_ORDER = [METHOD_GFN, METHOD_GFSN]


def _result_roots(*candidates: str) -> list[Path]:
    roots: list[Path] = []
    for name in candidates:
        p = RES / name
        if p.is_dir():
            roots.append(p)
    return roots


def _alpha_from_run(path: Path, summary: dict) -> float | None:
    if "reward_alpha" in summary and summary["reward_alpha"] is not None:
        return float(summary["reward_alpha"])
    meta = path.parent / "run_meta.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        if m.get("reward_alpha") is not None:
            return float(m["reward_alpha"])
    # directory tag ..._a2 / ..._a4
    name = path.parent.name
    m = re.search(r"_a(\d+(?:\.\d+)?)$", name)
    if m:
        return float(m.group(1))
    return None


def _method_key(path: Path, summary: dict) -> str | None:
    method = normalize_method(str(summary.get("method", "")))
    if method == METHOD_GFSN:
        return METHOD_GFSN
    if method != METHOD_GFN:
        return None
    alpha = _alpha_from_run(path, summary)
    if alpha is None or abs(alpha - 1.0) < 1e-9:
        return METHOD_GFN
    if abs(alpha - 2.0) < 1e-9:
        return METHOD_GFN_ALPHA_2
    if abs(alpha - 4.0) < 1e-9:
        return METHOD_GFN_ALPHA_4
    return None


def _load_summaries(roots: list[Path], *, bag: bool) -> list[dict]:
    rows = []
    seen: set[tuple] = set()
    for root in roots:
        for p in sorted(root.glob("*/summary.json")):
            d = json.loads(p.read_text())
            if d.get("status") != "ok":
                continue
            method = _method_key(p, d)
            if method is None:
                continue
            seed = int(d.get("seed", -1))
            if seed < 0 or seed > MAX_SEED:
                continue
            key = (method, seed, d.get("dim") if not bag else None)
            if key in seen:
                continue
            seen.add(key)
            if bag:
                f = d.get("metrics", {}).get("final", {})
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "er": f.get("reward_mean"),
                        "pmode": f.get("frac_mode"),
                        "modes": f.get("num_distinct_modes_found"),
                    }
                )
            else:
                m = d.get("metrics", {})
                rows.append(
                    {
                        "method": method,
                        "dim": int(d["dim"]),
                        "seed": seed,
                        "er": m.get("expected_return"),
                        "pmode": m.get("mass_on_modes"),
                        "cov": m.get("mode_coverage_exact"),
                    }
                )
    return rows


def load_hg():
    rows = _load_summaries(
        _result_roots("paper/hypergrid", "hypergrid_gfn_alpha"),
        bag=False,
    )
    seen: set[tuple] = set()
    out = []
    for r in rows:
        key = (r["method"], r["seed"], r.get("dim"))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def load_bag():
    return _load_summaries(_result_roots("paper/bag", "bag_gfn_alpha"), bag=True)


def agg(rows, method, dim=None, key="er"):
    sub = [r for r in rows if r["method"] == method and (dim is None or r["dim"] == dim)]
    vals = [r[key] for r in sub if r.get(key) is not None]
    if not vals:
        return None
    return st.mean(vals), st.pstdev(vals) if len(vals) > 1 else 0.0, len(vals)


def parse_bag_log(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(errors="ignore").splitlines():
        m = re.match(r"iteration (\d+) :(.*)", line)
        if not m:
            continue
        rec = {"iteration": int(m.group(1))}
        for k, v in re.findall(
            r"([A-Za-z_][A-Za-z0-9_]*):(-?[0-9.]+(?:[eE][-+]?\d+)?)", m.group(2)
        ):
            rec[k] = float(v)
        rows.append(rec)
    return rows


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    hg = load_hg()
    bag = load_bag()
    dims = sorted({r["dim"] for r in hg})

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), constrained_layout=True)
    for ax, (key, ylab) in zip(
        axes,
        [("er", r"$\mathbb{E}[R]$"), ("pmode", r"$\mathbb{P}(\mathrm{mode})$"), ("cov", "Mode cov.")],
    ):
        for method in HG_ORDER:
            xs, ys, es = [], [], []
            for d in dims:
                a = agg(hg, method, d, key)
                if a:
                    xs.append(d)
                    ys.append(a[0])
                    es.append(a[1] if a[2] > 1 else 0)
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=es,
                    marker="o",
                    capsize=3,
                    label=FIGURE_LABELS[method],
                    color=COL[method],
                    linewidth=1.5,
                )
        if key == "er":
            ax.axhline(2.501, ls="--", c="gray", lw=0.8, alpha=0.7)
        ax.set_xlabel("$d$")
        ax.set_ylabel(ylab)
        ax.set_xticks(dims)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(FIG / "fig_gfnx_hypergrid_main.pdf", bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), constrained_layout=True)
    for ax, (key, ylab) in zip(
        axes,
        [("er", r"$\mathbb{E}[R]$"), ("pmode", r"$\mathbb{P}(R{=}30)$"), ("modes", "Distinct modes")],
    ):
        xs, ys, es, labels, colors = [], [], [], [], []
        for i, method in enumerate(BAG_ORDER):
            a = agg(bag, method, key=key)
            if a:
                xs.append(i)
                ys.append(a[0])
                es.append(a[1] if a[2] > 1 else 0)
                labels.append(FIGURE_LABELS[method])
                colors.append(COL[method])
        if xs:
            ax.bar(xs, ys, width=0.55, yerr=es, capsize=4, color=colors)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
        ax.set_ylabel(ylab)
        if key == "er":
            ax.axhline(30, ls="--", c="gray", lw=0.8, alpha=0.7)
    fig.savefig(FIG / "fig_gfnx_bag_main.pdf", bbox_inches="tight")
    plt.close()

    # Training curves: GFSparseNet + GFN only (alpha is appendix-only).
    fig, ax = plt.subplots(figsize=(3.4, 2.2), constrained_layout=True)
    curve_roots = {
        METHOD_GFSN: ["paper/bag"],
        METHOD_GFN: ["paper/bag"],
    }
    for method in BAG_ORDER:
        curves = []
        for root_name in curve_roots[method]:
            root = RES / root_name
            if not root.is_dir():
                continue
            for p in sorted(root.glob("*/summary.json")):
                d = json.loads(p.read_text())
                if d.get("status") != "ok":
                    continue
                if _method_key(p, d) != method:
                    continue
                seed = int(d.get("seed", -1))
                if seed < 0 or seed > MAX_SEED:
                    continue
                log = parse_bag_log(p.parent / "train.log")
                if log:
                    curves.append(
                        {r["iteration"]: r.get("sampled_reward_avg", np.nan) for r in log}
                    )
        if not curves:
            continue
        its = sorted(set().union(*[c.keys() for c in curves]))
        mat = np.array([[c.get(it, np.nan) for it in its] for c in curves])
        mu = np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0)
        ax.plot(its, mu, color=COL[method], label=FIGURE_LABELS[method], lw=1.5)
        ax.fill_between(its, mu - sd, mu + sd, color=COL[method], alpha=0.2)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Sampled reward")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "fig_gfnx_bag_curve.pdf", bbox_inches="tight")
    plt.close()

    for method in HG_ORDER:
        ns = []
        for d in dims:
            a = agg(hg, method, d, "cov")
            ns.append(f"d{d}:{a[2] if a else 0}")
        print(f"HG {method}: {', '.join(ns)}")
    print(f"Wrote figures to {FIG} (HG runs={len(hg)}, Bag runs={len(bag)})")


if __name__ == "__main__":
    main()
