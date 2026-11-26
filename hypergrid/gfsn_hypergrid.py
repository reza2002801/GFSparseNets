"""GFSparseNet trainer for the gfnx HyperGrid environment."""

import functools
import logging
import os
import sys
from pathlib import Path
from typing import NamedTuple

# gfnx baselines ship utils.checkpoint / utils.logger; put gfnx src + baselines on path.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from paths import GFNX_SRC, GFNX_VENDOR  # noqa: E402

for _p in (str(GFNX_SRC), str(GFNX_VENDOR), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import chex
import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax_tqdm import loop_tqdm
from omegaconf import OmegaConf
from utils.checkpoint import save_checkpoint
from utils.logger import Writer

import gfnx
from gfnx.metrics import (
    ApproxDistributionMetricsModule,
    ELBOMetricsModule,
    EUBOMetricsModule,
    ExactDistributionMetricsModule,
    MultiMetricsModule,
    MultiMetricsState,
)

from method_registry import METHOD_GFSN  # noqa: E402
from hypergrid.policies import gfsn_policy, log_probs_as_logits  # noqa: E402
from hypergrid.rollout import gfsn_forward_rollout  # noqa: E402
from hypergrid.metrics_io import append_curve, finalize_run  # noqa: E402

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)
writer = Writer()
CURVES_PATH: Path | None = None

# Policy head / residual configuration. These are module-level because the
# loss and rollout run under jit and need them as Python constants (they change
# the traced computation, so they must not be traced values). `main` sets them
# from the hydra config before the training loop is built.
GFSN_HEAD = "softplus"
GFSN_BETA_REG = 0.1
GFSN_RESIDUAL_BETA = 0.1
GFSN_TAU = 0.3
GFSN_USE_LINEAR_REWARD = True

GFSN_METHOD_SPECS = {
    METHOD_GFSN: "softplus",
}


class MLPPolicy(eqx.Module):
    """
    A policy module that uses a Multi-Layer Perceptron (MLP) to generate
    forward and backward action logits.

    Args:
        input_size (int): The size of the input features.
        n_fwd_actions (int): Number of forward actions.
        n_bwd_actions (int): Number of backward actions.
        hidden_size (int): The size of the hidden layers in the MLP.
        train_backward_policy (bool): Flag indicating whether to train
            the backward policy.
        depth (int): The number of layers in the MLP.
        rng_key (chex.PRNGKey): Random key for initializing the MLP.

    Methods:
        __call__(x: chex.Array) -> chex.Array:
            Forward pass through the MLP network. Returns a dictionary
            containing forward logits and backward logits.
    """

    network: eqx.nn.MLP
    train_backward_policy: bool
    n_fwd_actions: int
    n_bwd_actions: int

    def __init__(
        self,
        input_size: int,
        n_fwd_actions: int,
        n_bwd_actions: int,
        hidden_size: int,
        train_backward_policy: bool,
        depth: int,
        rng_key: chex.PRNGKey,
    ):
        self.train_backward_policy = train_backward_policy
        self.n_fwd_actions = n_fwd_actions
        self.n_bwd_actions = n_bwd_actions

        output_size = self.n_fwd_actions
        if train_backward_policy:
            output_size += n_bwd_actions
        self.network = eqx.nn.MLP(
            in_size=input_size,
            out_size=output_size,
            width_size=hidden_size,
            depth=depth,
            key=rng_key,
        )

    def __call__(self, x: chex.Array) -> chex.Array:
        x = self.network(x)
        if self.train_backward_policy:
            forward_logits, backward_logits = jnp.split(x, [self.n_fwd_actions], axis=-1)
        else:
            forward_logits = x
            backward_logits = jnp.zeros(shape=(self.n_bwd_actions,), dtype=jnp.float32)
        return {
            "forward_logits": forward_logits,
            "backward_logits": backward_logits,
        }


# Define the train state that will be used in the training loop
class TrainState(NamedTuple):
    rng_key: chex.PRNGKey
    config: OmegaConf
    env: gfnx.HypergridEnvironment
    env_params: chex.Array
    model: MLPPolicy
    exploration_schedule: optax.Schedule
    tau_schedule: optax.Schedule
    logZ: chex.Array  # Added logZ here
    optimizer: optax.GradientTransformation
    opt_state: optax.OptState
    metrics_module: MultiMetricsModule
    metrics_state: MultiMetricsState
    eval_info: dict


@eqx.filter_jit
def train_step(idx: int, train_state: TrainState) -> TrainState:
    rng_key = train_state.rng_key
    num_envs = train_state.config.num_envs
    env = train_state.env
    env_params = train_state.env_params

    # Get model parameters and static parts
    policy_params, policy_static = eqx.partition(train_state.model, eqx.is_array)

    # Step 1. Generate a batch of trajectories
    rng_key, sample_traj_key = jax.random.split(rng_key)

    # Get epsilon exploration value from config
    cur_eps = train_state.exploration_schedule(idx)
    cur_tau = train_state.tau_schedule(idx)

    # Q function for the rollout: the forward head is read as Q(s, .),
    # not as softmax logits. The rollout applies the sparse projection itself,
    # because the projection needs the per-step validity mask.
    def q_fn(env_obs: gfnx.TObs, policy_params):
        current_model = eqx.combine(policy_params, policy_static)
        policy_outputs = jax.vmap(current_model, in_axes=(0,))(env_obs)
        # pass the raw head through as info: gfnx's trajectory-log-prob helper
        # (used for the rl_reward diagnostic below) expects "forward_logits"
        return policy_outputs["forward_logits"], policy_outputs

    traj_data, aux_info = gfsn_forward_rollout(
        rng_key=sample_traj_key,
        num_envs=num_envs,
        q_fn=q_fn,
        policy_params=policy_params,
        env=env,
        env_params=env_params,
        beta_reg=GFSN_BETA_REG,
        head=GFSN_HEAD,
        tau=cur_tau,
        epsilon=cur_eps,
    )
    # Compute the RL reward / ELBO (for logging purposes)
    _, log_pb_traj = gfnx.utils.forward_trajectory_log_probs(
        env, traj_data, env_params
    )
    rl_reward = log_pb_traj + aux_info["log_gfn_reward"] + aux_info["entropy"]

    # Step 2. Compute the loss
    # loss_fn now takes combined parameters (model_params and logZ)
    # It also needs static parts of the model to reconstruct it.
    def loss_fn(
        current_all_params: dict,
        static_model_parts: MLPPolicy,
        current_traj_data: gfnx.utils.TrajectoryData,
        current_env: gfnx.HypergridEnvironment,
        current_env_params: gfnx.HypergridEnvParams,
    ):
        """Full-trajectory balance residual for GFSparseNet.

        The network's forward head is read as Q(s, .); V comes analytically from
        the sparse projection, so there is no learned logZ / flow head here.
        """
        model_learnable_params = current_all_params["model_params"]
        model_to_call = eqx.combine(model_learnable_params, static_model_parts)

        policy_outputs_traj = jax.vmap(jax.vmap(model_to_call))(current_traj_data.obs)
        q_traj = policy_outputs_traj["forward_logits"]  # [B, T, A], read as Q

        invalid_fwd_mask = jax.vmap(current_env.get_invalid_mask, in_axes=(1, None), out_axes=1)(
            current_traj_data.state, current_env_params
        )
        valid = ~invalid_fwd_mask

        # policy head over every (batch, time) row
        _probs, v_traj, support, _roll = gfsn_policy(
            q_traj, valid, GFSN_BETA_REG, GFSN_HEAD, cur_tau
        )

        q_sa = jnp.take_along_axis(
            q_traj, jnp.expand_dims(current_traj_data.action, axis=-1), axis=-1
        ).squeeze(-1)

        live = ~current_traj_data.pad
        livef = live.astype(jnp.float32)
        psi = jnp.where(live, q_sa - v_traj, 0.0)          # [B, T]
        v_masked = jnp.where(live, v_traj, 0.0)

        # trajectory reward: log_gfn_reward is emitted per step, zero off-terminal.
        log_R = jnp.where(live, current_traj_data.log_gfn_reward, 0.0).sum(axis=1)
        R_target = jnp.exp(log_R) if GFSN_USE_LINEAR_REWARD else log_R

        flow = v_masked[:, 0] + psi.sum(axis=1)
        residual = GFSN_RESIDUAL_BETA * flow - R_target
        per_traj = residual**2

        aux = {
            "mean_support": (support * livef).sum() / jnp.maximum(livef.sum(), 1.0),
            "v0_mean": v_masked[:, 0].mean(),
            "log_R_mean": log_R.mean(),
            "traj_len": livef.sum(axis=1).mean(),
            "residual_abs": jnp.sqrt(per_traj).mean(),
        }
        return per_traj.mean(), aux

    # Prepare parameters for the loss function and gradient calculation
    # policy_params are model network parameters
    # policy_static are model static parts.
    params_for_loss = {"model_params": policy_params, "logZ": train_state.logZ}

    (mean_loss, loss_aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
        params_for_loss, policy_static, traj_data, env, env_params
    )

    # Step 3. Update parameters (model network and logZ)
    # `grads` is a dict {'model_params': ..., 'logZ': ...}
    # `optax_params_for_update` should match the structure given
    # to optimizer.init
    optax_params_for_update = {
        "model_params": policy_params,
        "logZ": train_state.logZ,
    }
    updates, new_opt_state = train_state.optimizer.update(
        grads, train_state.opt_state, optax_params_for_update
    )

    # Apply updates
    # updates contains the deltas for the model's learnable parameters.
    new_model = eqx.apply_updates(train_state.model, updates["model_params"])
    new_logZ = eqx.apply_updates(train_state.logZ, updates["logZ"])

    # Perform all the required logging
    metrics_state = train_state.metrics_module.update(
        train_state.metrics_state,
        rng_key=jax.random.key(0),  # This key is not used in the update method
        args=train_state.metrics_module.UpdateArgs(
            metrics_args={
                "approx_dist": ApproxDistributionMetricsModule.UpdateArgs(
                    states=aux_info["final_env_state"]
                ),
                "exact_dist": ExactDistributionMetricsModule.UpdateArgs(),
                "elbo": ELBOMetricsModule.UpdateArgs(),
                "eubo": EUBOMetricsModule.UpdateArgs(),
            }
        ),
    )

    # Perform evaluation computations if needed
    is_eval_step = idx % train_state.config.logging.eval_each == 0
    is_eval_step = is_eval_step | (idx + 1 == train_state.config.num_train_steps)

    metrics_state = jax.lax.cond(
        is_eval_step,
        lambda kwargs: train_state.metrics_module.process(**kwargs),
        lambda kwargs: kwargs["metrics_state"],  # Do nothing if not eval step
        {
            "metrics_state": metrics_state,
            "rng_key": jax.random.key(0),  # This key is not used in the process method
            "args": train_state.metrics_module.ProcessArgs(
                metrics_args={
                    "approx_dist": ApproxDistributionMetricsModule.ProcessArgs(
                        env_params=env_params
                    ),
                    "exact_dist": ExactDistributionMetricsModule.ProcessArgs(
                        policy_params=policy_params, env_params=train_state.env_params
                    ),
                    "elbo": ELBOMetricsModule.ProcessArgs(
                        policy_params=policy_params, env_params=train_state.env_params
                    ),
                    "eubo": EUBOMetricsModule.ProcessArgs(
                        policy_params=policy_params, env_params=train_state.env_params
                    ),
                }
            ),
        },
    )
    eval_info = jax.lax.cond(
        is_eval_step,
        lambda metrics_state: train_state.metrics_module.get(metrics_state),
        lambda metrics_state: train_state.eval_info,  # Do nothing if not eval step
        metrics_state,
    )

    # Perform the logging via JAX debug callback
    def logging_callback(
        idx: int,
        train_info: dict,
        eval_info: dict,
        cfg,
    ):
        train_info = {f"train/{key}": float(value) for key, value in train_info.items()}
        flat = {k.split("/", 1)[-1]: float(v) for k, v in train_info.items()}
        if idx % cfg.logging.eval_each == 0 or idx + 1 == cfg.num_train_steps:
            log.info(f"Step {idx}")
            log.info(train_info)
            eval_info = {
                f"eval/{key}": float(value)
                for key, value in eval_info.items()
                if "2d_marginal_distribution" not in key
            }
            log.info(eval_info)
            flat.update({k.split("/", 1)[-1]: float(v) for k, v in eval_info.items()
                         if "2d_marginal" not in k})
            if cfg.logging.use_writer and "eval/2d_marginal_distribution" in eval_info:
                pass

        if CURVES_PATH is not None and (
            idx % cfg.logging.eval_each == 0
            or idx + 1 == cfg.num_train_steps
            or idx % max(int(cfg.logging.track_each), 1) == 0
        ):
            append_curve(CURVES_PATH, idx, flat)

        if cfg.logging.use_writer and idx % cfg.logging.track_each == 0:
            writer.log(train_info)

    jax.debug.callback(
        logging_callback,
        idx,
        {
            "mean_loss": mean_loss,
            "entropy": aux_info["entropy"].mean(),
            "grad_norm": optax.tree_utils.tree_l2_norm(grads),
            "logZ": new_logZ,
            "mean_reward": jnp.exp(aux_info["log_gfn_reward"]).mean(),
            "mean_log_reward": aux_info["log_gfn_reward"].mean(),
            "rl_reward": rl_reward.mean(),
            "mean_support": loss_aux["mean_support"],
            "v0_mean": loss_aux["v0_mean"],
            "residual_abs": loss_aux["residual_abs"],
            "traj_len": loss_aux["traj_len"],
            "rollout_support": aux_info.get("mean_support", loss_aux["mean_support"]),
        },
        eval_info,
        train_state.config,
        ordered=True,
    )

    # Return the updated train state
    return train_state._replace(
        rng_key=rng_key,
        model=new_model,
        logZ=new_logZ,
        opt_state=new_opt_state,
        metrics_state=metrics_state,
        eval_info=eval_info,
    )


@hydra.main(config_path="configs/", config_name="gfsn_hypergrid", version_base=None)
def run_experiment(cfg: OmegaConf) -> None:
    global CURVES_PATH
    global GFSN_HEAD, GFSN_BETA_REG, GFSN_RESIDUAL_BETA, GFSN_TAU, GFSN_USE_LINEAR_REWARD
    # Log the configuration
    log.info(OmegaConf.to_yaml(cfg))

    out_dir = Path(
        cfg.logging.log_dir
        if cfg.logging.log_dir
        else hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    CURVES_PATH = out_dir / "curves.jsonl"
    if CURVES_PATH.exists():
        CURVES_PATH.unlink()

    # Resolve the method into module-level constants. These change the
    # traced computation (which head, which residual), so they are Python
    # constants rather than traced values.
    method = str(cfg.agent.method)
    if method not in GFSN_METHOD_SPECS:
        raise ValueError(f"unknown method {method!r}; expected one of {sorted(GFSN_METHOD_SPECS)}")
    GFSN_HEAD = GFSN_METHOD_SPECS[method]
    GFSN_BETA_REG = float(cfg.agent.beta_reg)
    GFSN_RESIDUAL_BETA = float(cfg.agent.residual_beta)
    GFSN_TAU = float(cfg.agent.tau)
    GFSN_USE_LINEAR_REWARD = bool(getattr(cfg.agent, "use_linear_reward", True))
    log.info(
        f"GFSparseNet method={method} head={GFSN_HEAD} beta_reg={GFSN_BETA_REG} "
        f"residual_beta={GFSN_RESIDUAL_BETA} tau={GFSN_TAU} "
        f"linear_reward={GFSN_USE_LINEAR_REWARD}"
    )

    rng_key = jax.random.PRNGKey(cfg.seed)
    env_init_key = jax.random.PRNGKey(cfg.env_init_seed)
    eval_init_key = jax.random.PRNGKey(cfg.eval_init_seed)

    reward_module_factory = {
        "easy": gfnx.EasyHypergridRewardModule,
        "hard": gfnx.HardHypergridRewardModule,
    }[cfg.environment.reward]
    reward_module = reward_module_factory()

    env = gfnx.environment.HypergridEnvironment(
        reward_module, dim=cfg.environment.dim, side=cfg.environment.side
    )
    env_params = env.init(env_init_key)

    rng_key, net_init_key = jax.random.split(rng_key)
    model = MLPPolicy(
        input_size=env.observation_space.shape[0],
        n_fwd_actions=env.action_space.n,
        n_bwd_actions=env.backward_action_space.n,
        hidden_size=cfg.network.hidden_size,
        train_backward_policy=cfg.agent.train_backward,
        depth=cfg.network.depth,
        rng_key=net_init_key,
    )

    # Partition the model into its learnable parameters and static parts
    policy_static = eqx.filter(model, eqx.is_array, inverse=True)

    def _invalid_mask_from_obs(env_obs: chex.Array) -> chex.Array:
        """Recover hypergrid's action mask from the observation.

        obs is one_hot(coord, side) flattened over dims, and
        ``get_invalid_mask`` is ``[coord == side-1] + [stop always valid]``,
        so the mask is recoverable exactly. The metrics modules only hand the
        policy an observation, but the sparse projection needs the mask (nu
        depends on the valid set), hence this reconstruction.
        """
        dim, side = env.dim, env.side
        coords = jnp.argmax(env_obs.reshape(env_obs.shape[0], dim, side), axis=-1)
        at_edge = coords == (side - 1)
        stop_col = jnp.zeros((env_obs.shape[0], 1), dtype=bool)
        return jnp.concatenate([at_edge, stop_col], axis=-1)

    def fwd_policy_fn(
        rng_key: chex.PRNGKey, env_obs: gfnx.TObs, current_policy_params
    ) -> chex.Array:
        del rng_key
        current_model = eqx.combine(current_policy_params, policy_static)
        policy_outputs = jax.vmap(current_model, in_axes=(0,))(env_obs)
        Q = policy_outputs["forward_logits"]
        valid = jnp.logical_not(_invalid_mask_from_obs(env_obs))
        train_probs, _V, _supp, _roll = gfsn_policy(Q, valid, GFSN_BETA_REG, GFSN_HEAD, GFSN_TAU)
        # return log pi: downstream does softmax(logits, where=valid), and
        # softmax(log pi) == pi, so the metrics see the true sparse policy
        log_pi = jnp.where(valid, jnp.log(jnp.maximum(train_probs, 1e-30)), -1e9)
        return log_pi, policy_outputs

    def bwd_policy_fn(
        rng_key: chex.PRNGKey, env_obs: gfnx.TObs, current_policy_params
    ) -> chex.Array:
        del rng_key
        current_model = eqx.combine(current_policy_params, policy_static)
        policy_outputs = jax.vmap(current_model, in_axes=(0,))(env_obs)
        return policy_outputs["backward_logits"], policy_outputs

    # Initialize logZ separately
    logZ = jnp.array(0.0)

    # Prepare parameters for Optax
    model_params_init = eqx.filter(model, eqx.is_array)
    initial_optax_params = {"model_params": model_params_init, "logZ": logZ}

    # Define parameter labels for multi_transform
    param_labels = {
        "model_params": jax.tree.map(lambda _: "network_lr", model_params_init),
        "logZ": "logZ_lr",
    }

    optimizer_defs = {
        "network_lr": optax.adam(learning_rate=cfg.agent.learning_rate),
        "logZ_lr": optax.adam(learning_rate=cfg.agent.logZ_learning_rate),
    }
    optimizer = optax.multi_transform(optimizer_defs, param_labels)
    opt_state = optimizer.init(initial_optax_params)

    exploration_schedule = optax.linear_schedule(
        init_value=cfg.agent.start_eps,
        end_value=cfg.agent.end_eps,
        transition_steps=cfg.agent.exploration_steps,
    )
    tau_schedule = optax.constant_schedule(GFSN_TAU)

    metrics_module = MultiMetricsModule({
        "approx_dist": ApproxDistributionMetricsModule(
            metrics=["tv", "kl", "2d_marginal_distribution"],
            env=env,
            buffer_size=cfg.logging.metric_buffer_size,
        ),
        "exact_dist": ExactDistributionMetricsModule(
            metrics=["tv", "kl", "2d_marginal_distribution"],
            env=env,
            fwd_policy_fn=fwd_policy_fn,
            batch_size=cfg.metrics.batch_size,
        ),
        "elbo": ELBOMetricsModule(
            env=env,
            env_params=env_params,
            fwd_policy_fn=fwd_policy_fn,
            n_rounds=cfg.metrics.n_rounds,
            batch_size=cfg.num_envs,
        ),
        "eubo": EUBOMetricsModule(
            env=env,
            env_params=env_params,
            bwd_policy_fn=bwd_policy_fn,
            n_rounds=cfg.metrics.n_rounds,
            batch_size=cfg.num_envs,
            rng_key=eval_init_key,
        ),
    })
    # Initialize the metrics state
    eval_init_key, _new_eval_init_key = jax.random.split(eval_init_key)
    metrics_state = metrics_module.init(
        eval_init_key,
        metrics_module.InitArgs(
            metrics_args={
                "approx_dist": ApproxDistributionMetricsModule.InitArgs(env_params=env_params),
                "exact_dist": ExactDistributionMetricsModule.InitArgs(env_params=env_params),
                "elbo": ELBOMetricsModule.InitArgs(),
                "eubo": EUBOMetricsModule.InitArgs(),
            }
        ),
    )
    eval_info = metrics_module.get(metrics_state)

    train_state = TrainState(
        rng_key=rng_key,
        config=cfg,
        env=env,
        env_params=env_params,
        model=model,
        logZ=logZ,
        optimizer=optimizer,
        opt_state=opt_state,
        metrics_module=metrics_module,
        metrics_state=metrics_state,
        eval_info=eval_info,
        exploration_schedule=exploration_schedule,
        tau_schedule=tau_schedule,
    )

    # Partition the initial TrainState into dynamic (jittable) and static parts
    train_state_params, train_state_static = eqx.partition(train_state, eqx.is_array)

    @functools.partial(jax.jit, donate_argnums=(1,))  # train_state_params is arg 1 (0-indexed)
    @loop_tqdm(cfg.num_train_steps, print_rate=cfg.logging["tqdm_print_rate"])
    def train_step_wrapper(idx: int, current_train_state_params) -> TrainState:  # Input is params
        # Recombine static and dynamic parts to get the full TrainState
        current_train_state = eqx.combine(current_train_state_params, train_state_static)
        # Call the original JITted train_step
        updated_train_state = train_step(idx, current_train_state)
        # Partition again before returning for the next iteration of the loop
        new_train_state_params, _ = eqx.partition(updated_train_state, eqx.is_array)
        return new_train_state_params

    # Initial train_state_params for the loop
    loop_init_val = train_state_params

    if cfg.logging.use_writer:
        log.info("Initialize writer")
        log_dir = (
            cfg.logging.log_dir
            if cfg.logging.log_dir
            else os.path.join(
                hydra.core.hydra_config.HydraConfig.get().runtime.output_dir, f"run_{os.getpid()}/"
            )
        )
        writer.init(
            writer_type=cfg.writer.writer_type,
            save_locally=cfg.writer.save_locally,
            log_dir=log_dir,
            entity=cfg.writer.entity,
            project=cfg.writer.project,
            tags=["GFSN", env.name.upper()],
            config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
        )

    log.info("Start training")
    # Run the training loop via jax lax.fori_loop
    final_train_state_params = jax.lax.fori_loop(  # Result will be params
        lower=0,
        upper=cfg.num_train_steps,
        body_fun=train_step_wrapper,  # body_fun now expects and returns params
        init_val=loop_init_val,  # Pass only the JAX array parts
    )
    final_train_state_params = jax.block_until_ready(final_train_state_params)

    # Save the final model
    final_train_state = eqx.combine(final_train_state_params, train_state_static)
    dir = (
        cfg.logging.checkpoint_dir
        if cfg.logging.checkpoint_dir
        else os.path.join(
            hydra.core.hydra_config.HydraConfig.get().runtime.output_dir,
            f"checkpoints_{os.getpid()}/",
        )
    )
    save_checkpoint(
        os.path.join(dir, "model_and_logZ"),
        {
            "model": final_train_state.model,
            "logZ": final_train_state.logZ,
        },
    )

    finalize_run(
        out_dir,
        method=method,
        cfg=cfg,
        env=env,
        env_params=env_params,
        eval_info=final_train_state.eval_info,
        metrics_state=final_train_state.metrics_state,
        extra={
            "beta_reg": GFSN_BETA_REG,
            "residual_beta": GFSN_RESIDUAL_BETA,
            "use_linear_reward": GFSN_USE_LINEAR_REWARD,
            "tau": GFSN_TAU,
            "head": GFSN_HEAD,
            "start_eps": float(cfg.agent.start_eps),
            "end_eps": float(cfg.agent.end_eps),
        },
    )
    log.info(f"Wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    run_experiment()
