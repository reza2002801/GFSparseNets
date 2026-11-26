"""Literature metrics for the Bag benchmark (Shen et al. 2023).

Computed directly from a batch of terminal ``BagState`` samples + their
(literal, vendored ``BagMDP.reward``) rewards -- no on-disk DB parsing is
needed here since Bag samples are cheap, lightweight python objects.

Metric suite, mirroring the mode-counting / diversity conventions used
elsewhere in this project's benchmarks:
  * reward statistics (mean / std / max / top-10 / top-100 mean)
  * **mode fraction / count**: fraction of samples landing in the literal,
    literature-defined ``mdp.modes`` set (reward == mode_reward == 30), and
    the number of *distinct* such mode states seen
  * substructure fraction: fraction with ``max_group_size >= substruct_size``
    (reward >= substructure_reward), including but not limited to modes
  * uniqueness: distinct terminal states / total sampled
  * diversity: mean pairwise ``mdp.dist_states`` (Hamming-style multiset
    distance) among the top-100 by reward
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def summarize_samples(mdp, states: Sequence, rewards: Sequence[float]) -> Dict[str, float]:
    rewards = np.asarray(list(rewards), dtype=np.float64)
    n = len(states)
    out: Dict[str, float] = {
        "n_samples": float(n),
        "reward_mean": float(rewards.mean()) if n else 0.0,
        "reward_std": float(rewards.std()) if n else 0.0,
        "reward_max": float(rewards.max()) if n else 0.0,
    }
    if n == 0:
        return out

    order = np.argsort(-rewards)
    top10 = order[: min(10, n)]
    top100 = order[: min(100, n)]
    out["top10_reward_mean"] = float(rewards[top10].mean())
    out["top100_reward_mean"] = float(rewards[top100].mean())

    is_mode = np.array([bool(s in mdp.modes) for s in states])
    is_sub = np.array([s.max_group_size() >= mdp.substruct_size for s in states])
    out["frac_mode"] = float(is_mode.mean())
    out["frac_substructure"] = float(is_sub.mean())
    out["num_distinct_modes_found"] = float(len({s for s, m in zip(states, is_mode) if m}))

    unique_states = set(states)
    out["unique_count"] = float(len(unique_states))
    out["unique_frac"] = float(len(unique_states) / n)

    top_states = [states[i] for i in top100]
    if len(top_states) > 1:
        dists = []
        for i in range(len(top_states)):
            for j in range(i + 1, len(top_states)):
                dists.append(mdp.dist_states(top_states[i], top_states[j]))
        out["top100_mean_pairwise_dist"] = float(np.mean(dists))
    else:
        out["top100_mean_pairwise_dist"] = 0.0

    return out
