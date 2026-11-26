"""GFSparseNet trainer for the vendored Bag MDP."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from method_registry import METHOD_GFN, METHOD_GFSN  # noqa: E402

from .policies import compute_policy

LIBRARY_METHODS = (METHOD_GFN,)
METHOD_SPECS = {METHOD_GFSN: ("softplus", "balance")}


def num_back_actions(state) -> int:
    if state.is_leaf:
        return 1
    return max(len(state.content), 1)


class GFSparseNetBagTrainer:
    """GFSparseNet on Bag: softplus sparse head + full-trajectory balance loss."""

    def __init__(
        self,
        mdp,
        actor,
        beta_reg: float = 0.3,
        residual_beta: float = 0.3,
        tau: float = 0.3,
        device: str = "cpu",
        epsilon: float = 0.1,
        lr: float = 1e-4,
        use_linear_reward: bool = True,
    ):
        self.mdp = mdp
        self.device = torch.device(device)
        self.bag_size = int(mdp.forced_stop_len)
        self.n_actions = len(mdp.fwd_actions)
        self.beta_reg = float(beta_reg)
        self.residual_beta = float(residual_beta)
        self.tau = float(tau)
        self.use_linear_reward = bool(use_linear_reward)
        self.epsilon = float(epsilon)

        self.net = actor.net_forward_sa().to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=float(lr))
        self._clip_params = list(self.net.parameters())

    def _mask_for_step(self, t: int, batch_size: int) -> torch.Tensor:
        row = torch.zeros(self.n_actions, dtype=torch.bool, device=self.device)
        if t < self.bag_size:
            row[1:] = True
        else:
            row[0] = True
        return row.unsqueeze(0).expand(batch_size, -1)

    def sample_and_loss(self, batch_size: int):
        B = batch_size
        T = self.bag_size + 1
        states = [self.mdp.root() for _ in range(B)]

        Psi_list: List[torch.Tensor] = []
        V_list: List[torch.Tensor] = []
        support_list: List[torch.Tensor] = []

        for t in range(T):
            mask = self._mask_for_step(t, B)
            Q = self.net(states)
            train_probs, V, support, roll_probs = compute_policy(
                Q, mask, self.beta_reg, "softplus", self.tau
            )
            roll_probs = roll_probs / roll_probs.sum(-1, keepdim=True).clamp(min=1e-12)
            if self.epsilon > 0.0:
                uniform = mask.float() / mask.float().sum(-1, keepdim=True).clamp(min=1.0)
                roll_probs = (1.0 - self.epsilon) * roll_probs + self.epsilon * uniform
            action_idx = torch.multinomial(roll_probs, 1).squeeze(-1)

            rows = torch.arange(B, device=self.device)
            Q_a = Q[rows, action_idx]
            Psi = Q_a - V

            next_states = []
            for i in range(B):
                act = self.mdp.fwd_actions[int(action_idx[i])]
                nxt = self.mdp.transition_fwd(states[i], act)
                if nxt is None:
                    raise RuntimeError(f"invalid action at step {t}")
                next_states.append(nxt)

            Psi_list.append(Psi)
            V_list.append(V)
            support_list.append(support)
            states = next_states

        leaf_states = states
        rewards = torch.tensor(
            [self.mdp.reward(s) for s in leaf_states], dtype=torch.float32, device=self.device
        )
        R_target = rewards if self.use_linear_reward else torch.log(rewards.clamp(min=1e-12))

        Psi = torch.stack(Psi_list, dim=1)
        V = torch.stack(V_list, dim=1)
        support = torch.stack(support_list, dim=1)

        flow = V[:, 0] + Psi.sum(dim=1)
        residual = self.residual_beta * flow - R_target
        loss = residual.pow(2).mean()

        info = {
            "loss": float(loss.detach()),
            "mean_support": float(support.mean().detach()),
            "traj_lens": float(T),
            "residual_abs": float(residual.detach().abs().mean()),
            "flow_mean": float(flow.detach().mean()),
            "tau": self.tau,
            "sampled_reward_avg": float(rewards.mean()),
        }
        return loss, info, leaf_states, rewards

    def train_step(self, batch_size: int):
        loss, info, leaf_states, rewards = self.sample_and_loss(batch_size)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self._clip_params, 10.0, error_if_nonfinite=True)
        self.optimizer.step()
        return info, leaf_states, rewards
