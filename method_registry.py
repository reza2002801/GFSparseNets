"""Paper method names for GFN vs GFSparseNet reproduction."""

from __future__ import annotations

import os
from typing import Iterable, Mapping

# Values written to summary.json and run-directory prefixes.
METHOD_GFN = "gfn"
METHOD_GFSN = "gfsn"

MAIN_COMPARISON_METHODS: tuple[str, ...] = (METHOD_GFN, METHOD_GFSN)

# Table grouping keys for reward-sharpened GFN appendix (not stored as methods).
METHOD_GFN_ALPHA_2 = "gfn_a2"
METHOD_GFN_ALPHA_4 = "gfn_a4"

ALPHA_COMPARISON_METHODS: tuple[str, ...] = (
    METHOD_GFN,
    METHOD_GFN_ALPHA_2,
    METHOD_GFN_ALPHA_4,
    METHOD_GFSN,
)

PAPER_LABELS: Mapping[str, str] = {
    METHOD_GFN: "GFN",
    METHOD_GFSN: "GFSN",
}

PAPER_LABELS_LONG: Mapping[str, str] = {
    METHOD_GFN: "GFN (trajectory-balance GFlowNet)",
    METHOD_GFSN: "GFSparseNet (Generative Flow Sparsenet)",
}

PAPER_LABELS_GFN_ALPHA: Mapping[str, str] = {
    METHOD_GFN: r"GFN ($\alpha{=}1$)",
    METHOD_GFN_ALPHA_2: r"GFN ($\alpha{=}2$)",
    METHOD_GFN_ALPHA_4: r"GFN ($\alpha{=}4$)",
    METHOD_GFSN: PAPER_LABELS[METHOD_GFSN],
}

# Synonyms accepted on the CLI.
METHOD_ALIASES: Mapping[str, str] = {
    "gflownet": METHOD_GFN,
    "gfsparsenet": METHOD_GFSN,
    "gfsparse": METHOD_GFSN,
    "gfsparse_net": METHOD_GFSN,
}

ENV_GFN_FIXED_PB = "GFN_FIXED_PB"


def normalize_method(method: str) -> str:
    """Map CLI synonyms to canonical method ids."""
    key = method.strip().lower()
    return METHOD_ALIASES.get(key, key)


def paper_label(method: str, *, long: bool = False, alpha_table: bool = False) -> str:
    internal = normalize_method(method)
    if alpha_table and internal in PAPER_LABELS_GFN_ALPHA:
        return PAPER_LABELS_GFN_ALPHA[internal]
    labels = PAPER_LABELS_LONG if long else PAPER_LABELS
    return labels.get(internal, internal)


def is_gfn_method(method: str) -> bool:
    return normalize_method(method) == METHOD_GFN


def is_gfsn_method(method: str) -> bool:
    return normalize_method(method) == METHOD_GFSN


def gfn_fixed_pb_enabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return env.get(ENV_GFN_FIXED_PB, "0") == "1"


def expand_method_choices(internal_choices: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(internal_choices) | set(METHOD_ALIASES.keys())))
