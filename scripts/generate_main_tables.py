#!/usr/bin/env python3
"""Generate main HyperGrid/Bag tables and appendix alpha-GFN tables."""

from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from method_registry import (  # noqa: E402
    ALPHA_COMPARISON_METHODS,
    MAIN_COMPARISON_METHODS,
    METHOD_GFN,
    METHOD_GFN_ALPHA_2,
    METHOD_GFN_ALPHA_4,
    METHOD_GFSN,
    PAPER_LABELS,
    PAPER_LABELS_GFN_ALPHA,
    normalize_method,
)

RES = ROOT / "results"
FIG = ROOT / "figures"
MAX_SEED = 4
DIMS = (2, 3, 4, 5, 6)

MAIN_TABLE_LABELS = dict(PAPER_LABELS)
ALPHA_TABLE_LABELS = dict(PAPER_LABELS_GFN_ALPHA)


def _alpha_from_run(path: Path, summary: dict) -> float | None:
    if summary.get("reward_alpha") is not None:
        return float(summary["reward_alpha"])
    meta = path.parent / "run_meta.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        if m.get("reward_alpha") is not None:
            return float(m["reward_alpha"])
    m = re.search(r"_a(\d+(?:\.\d+)?)$", path.parent.name)
    return float(m.group(1)) if m else None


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


def _load(roots: list[str], *, bag: bool) -> list[dict]:
    rows = []
    seen: set[tuple] = set()
    for name in roots:
        root = RES / name
        if not root.is_dir():
            continue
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
            key = (method, seed, None if bag else d.get("dim"))
            if key in seen:
                continue
            seen.add(key)
            d = dict(d)
            d["_method"] = method
            rows.append(d)
    return rows


def mean_std(vals):
    if not vals:
        return None
    mu = st.mean(vals)
    sd = st.pstdev(vals) if len(vals) > 1 else 0.0
    return mu, sd, len(vals)


def fmt(mu: float, sd: float, nd: int = 3, n: int = 5) -> str:
    if nd == 0:
        body = f"{int(round(mu))}" if abs(sd) < 0.5 else f"{int(round(mu))}\\pm {int(round(sd))}"
    else:
        if abs(sd) < 0.5 * 10 ** (-nd):
            body = f"{mu:.{nd}f}"
        else:
            body = f"{mu:.{nd}f}\\pm {sd:.{nd}f}"
    if n < 5:
        body += r"\textsuperscript{\dag}"
    return body


def best_mask(cells: list[tuple[float | None, str]], higher_better: bool = True) -> list[str]:
    nums = [c[0] for c in cells if c[0] is not None]
    if not nums:
        return [c[1] for c in cells]
    best = max(nums) if higher_better else min(nums)
    out = []
    for val, text in cells:
        if val is not None and abs(val - best) < 1e-12:
            out.append(f"\\mathbf{{{text}}}")
        else:
            out.append(text)
    return out


def write_hg(rows: list[dict], methods, labels, path: Path, caption: str, label: str) -> None:
    lines = [
        f"% Auto-generated: {path.name}",
        "\\begin{table}[t]",
        "  \\centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        "  \\small",
        "  \\setlength{\\tabcolsep}{4pt}",
        "  \\begin{tabular}{@{}lcccc@{}}",
        "    \\toprule",
        "    $d$ & Method & $\\mathbb{E}[R]$ & $\\mathbb{P}(\\mathrm{mode})$ & Mode cov. \\\\",
        "    \\midrule",
    ]
    for d in DIMS:
        block = []
        for method in methods:
            sub = [r for r in rows if r["_method"] == method and int(r["dim"]) == d]
            er = mean_std([r["metrics"]["expected_return"] for r in sub])
            pm = mean_std([r["metrics"]["mass_on_modes"] for r in sub])
            cov = mean_std([r["metrics"]["mode_coverage_exact"] for r in sub])
            if er is None:
                block.append((method, None, "---", None, "---", None, "---"))
                continue
            block.append(
                (
                    method,
                    er[0],
                    fmt(er[0], er[1], 3, er[2]),
                    pm[0],
                    fmt(pm[0], pm[1], 3, pm[2]),
                    cov[0],
                    fmt(cov[0], cov[1], 3, cov[2]),
                )
            )
        er_txt = best_mask([(b[1], b[2]) for b in block], True)
        pm_txt = best_mask([(b[3], b[4]) for b in block], True)
        cov_txt = best_mask([(b[5], b[6]) for b in block], True)
        n_methods = len(block)
        for i, b in enumerate(block):
            dcol = f"\\multirow{{{n_methods}}}{{*}}{{{d}}}" if i == 0 else ""
            lines.append(
                f"    {dcol} & {labels[b[0]]} & ${er_txt[i]}$ & ${pm_txt[i]}$ & ${cov_txt[i]}$ \\\\"
            )
        if d != DIMS[-1]:
            lines.append("    \\midrule")
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ]
    path.write_text("\n".join(lines))


def write_bag(rows: list[dict], methods, labels, path: Path, caption: str, label: str) -> None:
    lines = [
        f"% Auto-generated: {path.name}",
        "\\begin{table}[t]",
        "  \\centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        "  \\small",
        "  \\begin{tabular}{@{}lccc@{}}",
        "    \\toprule",
        "    Method & $\\mathbb{E}[R]$ & $\\mathbb{P}(R{=}30)$ & Distinct modes \\\\",
        "    \\midrule",
    ]
    block = []
    for method in methods:
        sub = [r for r in rows if r["_method"] == method]
        if not sub:
            continue
        er = mean_std([r["metrics"]["final"]["reward_mean"] for r in sub])
        pm = mean_std([r["metrics"]["final"]["frac_mode"] for r in sub])
        md = mean_std([r["metrics"]["final"]["num_distinct_modes_found"] for r in sub])
        assert er and pm and md
        block.append(
            (
                method,
                er[0],
                fmt(er[0], er[1], 2, er[2]),
                pm[0],
                fmt(pm[0], pm[1], 2, pm[2]),
                md[0],
                fmt(md[0], md[1], 0, md[2]),
            )
        )
    er_txt = best_mask([(b[1], b[2]) for b in block], True)
    pm_txt = best_mask([(b[3], b[4]) for b in block], True)
    md_txt = best_mask([(b[5], b[6]) for b in block], True)
    for i, b in enumerate(block):
        lines.append(
            f"    {labels[b[0]]} & ${er_txt[i]}$ & ${pm_txt[i]}$ & ${md_txt[i]}$ \\\\"
        )
    lines += [
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    hg = _load(["paper/hypergrid", "hypergrid_gfn_alpha"], bag=False)
    bag = _load(["paper/bag", "bag_gfn_alpha"], bag=True)

    write_hg(
        hg,
        MAIN_COMPARISON_METHODS,
        MAIN_TABLE_LABELS,
        FIG / "tab_gfnx_hg.tex",
        r"\textbf{HyperGrid} ($H{=}8$, $R_0{=}0.1$). Comparing GFlowNetwork (GFN) and "
        r"GFSparseNet (GFSN). Mean $\pm$ std over up to five seeds ($\{0,1,2,3,4\}$). "
        r"Mode coverage is exact: fraction of optimal corners receiving terminal mass. "
        r"$\textsuperscript{\dag}$: fewer than five seeds available.",
        "tab:gfnx-hg",
    )
    write_bag(
        bag,
        MAIN_COMPARISON_METHODS,
        MAIN_TABLE_LABELS,
        FIG / "tab_gfnx_bag.tex",
        r"\textbf{Bag} (Shen et al.; $3160$ modes). GFN vs GFSN. "
        r"Mean $\pm$ std over five seeds.",
        "tab:gfnx-bag",
    )
    write_hg(
        hg,
        ALPHA_COMPARISON_METHODS,
        ALPHA_TABLE_LABELS,
        FIG / "tab_gfnx_hg_alpha.tex",
        r"\textbf{HyperGrid reward-sharpened GFN.} Train on $\alpha\log R(x)$ with $\alpha\in\{1,2,4\}$ "
        r"(uniform $P_B$ for $\alpha{=}1$; $\alpha\in\{2,4\}$ from the alpha sweep), evaluate on raw $R$. "
        r"GFSN included for reference. Mean $\pm$ std over up to five seeds; "
        r"$\textsuperscript{\dag}$: fewer than five seeds.",
        "tab:gfnx-hg-alpha",
    )
    write_bag(
        bag,
        ALPHA_COMPARISON_METHODS,
        ALPHA_TABLE_LABELS,
        FIG / "tab_gfnx_bag_alpha.tex",
        r"\textbf{Bag reward-sharpened GFN.} Train on $\alpha\log R(x)$ with $\alpha\in\{1,2,4\}$, "
        r"evaluate on raw $R$ (fixed uniform $P_B$). GFSN included for reference. "
        r"Mean $\pm$ std over five seeds.",
        "tab:gfnx-bag-alpha",
    )
    print(f"Wrote main + alpha tables under {FIG}")


if __name__ == "__main__":
    main()
