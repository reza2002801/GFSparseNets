#!/usr/bin/env python3
"""Regenerate tab_tau_fixed_{hg,bag}.tex from GFSparseNet (full traj) tau sweep."""

from __future__ import annotations

import json
import re
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method_registry import METHOD_GFSN  # noqa: E402

HG_ROOT = ROOT / "results/hypergrid_tau_sweep"
BAG_ROOT = ROOT / "results/bag_tau_sweep"
OUT = ROOT / "figures"
TAUS = ("0.05", "0.1", "0.2", "0.3", "0.5", "1")


def fmt_cell(vals: list[float]) -> str:
    if not vals:
        return "---"
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{stats.mean(vals):.2f}{{\\pm}}{stats.pstdev(vals):.2f}"


def tex_cell(inner: str, bold: bool = False) -> str:
    if inner == "---":
        return inner
    if bold:
        return f"$\\mathbf{{{inner}}}$"
    return f"${inner}$"


def load_hg() -> dict[int, dict[str, list[float]]]:
    out: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for d in HG_ROOT.iterdir():
        if not d.is_dir():
            continue
        m = re.match(rf"{METHOD_GFSN}_d(\d+)_.*_t([\d.]+)_eps", d.name)
        if not m:
            continue
        s = d / "summary.json"
        if not s.exists():
            continue
        j = json.loads(s.read_text())
        if j.get("status") != "ok":
            continue
        dim, tau = int(m.group(1)), m.group(2)
        out[dim][tau].append(j["metrics"]["mode_coverage_exact"])
    return out


def load_bag() -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for d in BAG_ROOT.iterdir():
        if not d.is_dir() or not d.name.startswith(f"{METHOD_GFSN}_s"):
            continue
        m = re.search(r"_t([\d.]+)_eps", d.name)
        if not m:
            continue
        s = d / "summary.json"
        if not s.exists():
            continue
        j = json.loads(s.read_text())
        if j.get("status") != "ok":
            continue
        tau = m.group(1)
        fin = j["metrics"]["final"]
        out[tau]["er"].append(fin["reward_mean"])
        out[tau]["frac"].append(fin["frac_mode"])
        out[tau]["modes"].append(fin["num_distinct_modes_found"])
    return out


def write_hg_table(hg: dict[int, dict[str, list[float]]]) -> None:
    lines = [
        "% Auto-generated: GFSparseNet full traj fixed-tau ablation (HyperGrid).",
        "\\begin{table}[t]",
        "  \\centering",
        "  \\small",
        "  \\setlength{\\tabcolsep}{3.5pt}",
        "  \\caption{\\textbf{HyperGrid: fixed softplus temperature.} "
        "GFSparseNet (full trajectory) with constant $\\tau$ (no annealing), "
        "$\\beta{=}0.1$, $\\varepsilon{=}0.1$, $62{,}500$ steps. "
        "Exact mode coverage. Mean $\\pm$ std over up to three seeds; "
        "main setting $\\tau{=}0.3$ highlighted.}",
        "  \\label{tab:tau-fixed-hg}",
        "  \\begin{tabular}{@{}lcccccc@{}}",
        "    \\toprule",
        "    $d$ & $\\tau{=}0.05$ & $\\tau{=}0.1$ & $\\tau{=}0.2$ & "
        "$\\tau{=}0.3$ & $\\tau{=}0.5$ & $\\tau{=}1$ \\\\",
        "    \\midrule",
    ]
    for dim in range(2, 7):
        row = [f"    {dim}"]
        for tau in TAUS:
            row.append(tex_cell(fmt_cell(hg.get(dim, {}).get(tau, [])), bold=(tau == "0.3")))
        lines.append(" & ".join(row) + " \\\\")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ]
    (OUT / "tab_tau_fixed_hg.tex").write_text("\n".join(lines))


def write_bag_table(bag: dict[str, dict[str, list[float]]]) -> None:
    def row(tau: str, bold: bool = False) -> str:
        er = tex_cell(fmt_cell(bag.get(tau, {}).get("er", [])), bold)
        fr = tex_cell(fmt_cell(bag.get(tau, {}).get("frac", [])), bold)
        mo = tex_cell(fmt_cell(bag.get(tau, {}).get("modes", [])), bold)
        return f"    ${tau}$ & {er} & {fr} & {mo} \\\\"

    lines = [
        "% Auto-generated: GFSparseNet full traj fixed-tau ablation (Bag).",
        "\\begin{table}[t]",
        "  \\centering",
        "  \\small",
        "  \\caption{\\textbf{Bag: fixed softplus temperature.} "
        "GFSparseNet (full trajectory) with constant $\\tau$ (no annealing), "
        "$\\beta{=}0.3$, $\\varepsilon{=}0.1$, $40{,}000$ steps. "
        "Metrics from $2000$ terminal samples. Mean $\\pm$ std over three seeds.}",
        "  \\label{tab:tau-fixed-bag}",
        "  \\begin{tabular}{@{}lccc@{}}",
        "    \\toprule",
        "    $\\tau$ & $\\mathbb{E}[R]$ & $\\mathbb{P}(R{=}30)$ & Distinct modes \\\\",
        "    \\midrule",
    ]
    for tau in TAUS:
        lines.append(row(tau, bold=(tau == "0.3")))
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ]
    (OUT / "tab_tau_fixed_bag.tex").write_text("\n".join(lines))


def main() -> None:
    hg = load_hg()
    bag = load_bag()
    write_hg_table(hg)
    write_bag_table(bag)
    complete = sum(
        1
        for dim in range(2, 7)
        for tau in TAUS
        if len(hg.get(dim, {}).get(tau, [])) >= 3
    )
    print(f"Wrote tables to {OUT}")
    print(f"HG cells with 3/3 seeds: {complete}/30")


if __name__ == "__main__":
    main()
