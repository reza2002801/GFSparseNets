"""Rollout that samples from the GFSparseNet sparse policy head.

gfnx's ``generic_rollout`` calls ``policy_fn(rng, obs, params) -> logits`` and
then does ``softmax(logits, where=valid)``. The sparse projection needs the
validity mask (the threshold nu depends on which actions are in the valid set),
and the mask is only available *inside* the rollout, not to ``policy_fn``.

So this mirrors gfnx's rollout but computes the policy from Q **with** the
mask. Everything else -- padding/done bookkeeping, the returned TrajectoryData
layout, the aux statistics -- matches gfnx so downstream metrics modules and
losses are unchanged.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import chex
import jax
import jax.numpy as jnp
from gfnx.utils.rollout import TrajectoryData

from .policies import gfsn_policy

NEG = -1e9


def gfsn_forward_rollout(
    rng_key: chex.PRNGKey,
    num_envs: int,
    q_fn: Callable,
    policy_params: Any,
    env,
    env_params,
    beta_reg: float,
    head: str,
    tau: float,
    epsilon: float = 0.0,
):
    """Forward rollout sampling from the GFSparseNet policy.

    Args:
        q_fn: ``q_fn(obs, params) -> (Q, info)`` where Q is [B, A], read as
            action values (not softmax logits).
        beta_reg / head / tau: policy head configuration.
        epsilon: probability of taking a uniform-random valid action instead
            (epsilon-greedy exploration, matching gfnx's own convention).
    """
    init_obs, init_state = env.reset(num_envs, env_params)

    @chex.dataclass
    class TrajSamplingState:
        env_obs: Any
        env_state: Any
        rng_key: chex.PRNGKey
        policy_params: Any
        env_params: Any

    @functools.partial(jax.jit, donate_argnums=(0,))
    def step(traj_step_state: TrajSamplingState, _: None):
        env_params_ = traj_step_state.env_params
        env_state = traj_step_state.env_state
        env_obs = traj_step_state.env_obs
        rng_key = traj_step_state.rng_key

        rng_key, policy_key, sample_key, eps_key = jax.random.split(rng_key, 4)

        invalid_mask = env.get_invalid_mask(env_state, env_params_)
        valid = jnp.logical_not(invalid_mask)

        Q, policy_info = q_fn(env_obs, traj_step_state.policy_params)

        _train_probs, V, support, roll_probs = gfsn_policy(Q, valid, beta_reg, head, tau)

        # epsilon-greedy: mix in the uniform-over-valid policy
        uniform = valid.astype(jnp.float32)
        uniform = uniform / jnp.maximum(uniform.sum(-1, keepdims=True), 1e-12)
        take_uniform = jax.random.bernoulli(eps_key, epsilon, (roll_probs.shape[0],))
        sample_probs = jnp.where(take_uniform[..., None], uniform, roll_probs)

        # sample_action expects log-probabilities
        sample_log_probs = jnp.where(valid, jnp.log(jnp.maximum(sample_probs, 1e-30)), NEG)
        action = env.sample_action(sample_key, sample_log_probs)

        next_obs, next_env_state, log_gfn_reward, done, step_info = env.step(
            env_state, action, env_params_
        )

        # log-prob of the taken action under the *training* policy, for logging
        train_log_probs = jnp.where(valid, jnp.log(jnp.maximum(_train_probs, 1e-30)), NEG)
        sampled_log_probs = jnp.take_along_axis(
            train_log_probs, action[..., None], axis=-1
        ).squeeze(-1)

        info = {
            "entropy": -jnp.sum(
                jnp.where(invalid_mask, 0.0, _train_probs * train_log_probs), axis=-1
            ),
            "sampled_log_prob": sampled_log_probs,
            "support": support,
            "V": V,
            **step_info,
            **policy_info,
        }

        traj_data = TrajectoryData(
            obs=env_obs,
            state=env_state,
            action=action,
            log_gfn_reward=log_gfn_reward,
            done=done,
            pad=next_env_state.is_pad,
            info=info,
        )
        next_state = traj_step_state.replace(
            env_obs=next_obs, env_state=next_env_state, rng_key=rng_key
        )
        return next_state, traj_data

    final_state, traj_data = jax.lax.scan(
        f=step,
        init=TrajSamplingState(
            env_obs=init_obs,
            env_state=init_state,
            rng_key=rng_key,
            policy_params=policy_params,
            env_params=env_params,
        ),
        xs=None,
        length=env.max_steps_in_episode + 1,
    )

    traj_data = jax.tree.map(
        lambda x: jnp.transpose(x, axes=(1, 0) + tuple(range(2, x.ndim))), traj_data
    )

    live = jnp.logical_not(traj_data.pad)
    return traj_data, {
        "entropy": jnp.sum(jnp.where(traj_data.pad, 0.0, traj_data.info["entropy"]), axis=1),
        "final_env_state": final_state.env_state,
        "log_gfn_reward": jnp.sum(jnp.where(traj_data.pad, 0.0, traj_data.log_gfn_reward), axis=1),
        "trajectory_length": jnp.sum(live, axis=1),
        "mean_support": jnp.sum(jnp.where(live, traj_data.info["support"], 0.0))
        / jnp.maximum(jnp.sum(live), 1.0),
    }
