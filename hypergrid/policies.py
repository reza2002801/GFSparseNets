"""Softplus sparse policy head in JAX (GFSparseNet on HyperGrid).

The network's forward head is interpreted as Q(s, .) rather than as softmax
logits. The head solves a threshold nu against a normalization constraint,
with a uniform reference measure lam_a = 1/n_valid over valid actions:

  pi_a = lam_a * tau*softplus((Q_a - nu)/tau) / (2 beta)

which recovers the sparsemax policy pi_a = lam_a [Q_a - nu]_+ / (2 beta) as
tau -> 0, and a state value

  V = nu + beta * sum_a lam_a + sum_a lam_a * pos_a^2 / (4 beta)

nu is found by fixed-iteration bisection on an analytic bracket, which is
jit/vmap friendly (no data-dependent control flow, no device syncs).
"""

from __future__ import annotations

import chex
import jax
import jax.numpy as jnp

EPS = 1e-12
NEG = -1e9
BISECT_ITERS = 40


def lam_from_mask(valid: chex.Array) -> chex.Array:
    """Uniform reference measure over valid actions."""
    n_valid = jnp.maximum(valid.sum(axis=-1, keepdims=True), 1.0)
    return valid.astype(jnp.float32) / n_valid


def _nu_all_active(Q: chex.Array, valid: chex.Array, lam: chex.Array, beta: float) -> chex.Array:
    """nu of the all-active linear solve sum_a lam_a (Q_a - nu) = 2 beta.

    softplus >= relu, so the head puts at least this much mass at a given nu
    and this is a valid lower bracket.
    """
    Q0 = jnp.where(valid, Q, 0.0)
    lam_sum = jnp.maximum(lam.sum(-1), EPS)
    return ((lam * Q0).sum(-1) - 2.0 * beta) / lam_sum


def _bisect(g_fn, lo: chex.Array, hi: chex.Array, iters: int = BISECT_ITERS) -> chex.Array:
    """Bisect a row-wise decreasing g(nu)=0 on a bracket known to contain the root."""

    def body(_, carry):
        lo, hi = carry
        mid = 0.5 * (lo + hi)
        pos = g_fn(mid) > 0
        return (jnp.where(pos, mid, lo), jnp.where(pos, hi, mid))

    lo, hi = jax.lax.fori_loop(0, iters, body, (lo, hi))
    return 0.5 * (lo + hi)


def softplus_policy(Q: chex.Array, valid: chex.Array, beta: float, tau: float):
    """Softplus-smoothed sparse head. Returns (probs, nu, V, support)."""
    lam = lam_from_mask(valid)
    Qm = jnp.where(valid, Q, NEG)
    q_max = Qm.max(axis=-1)
    validf = valid.astype(jnp.float32)

    def smooth_pos(nu):
        arg = (Q - nu[..., None]) / tau
        return tau * jax.nn.softplus(arg) * validf

    def g(nu):
        return (lam * smooth_pos(nu)).sum(-1) - 2.0 * beta

    # for nu > q_max, tau*softplus((Q-nu)/tau) <= tau*exp(-(nu-q_max)/tau),
    # so g < 2 beta once nu > q_max + tau*log(lam_sum*tau/(2 beta))
    lam_sum = jnp.maximum(lam.sum(-1), EPS)
    excess = tau * jnp.log(jnp.maximum(lam_sum * tau / (2.0 * beta), 1.0))
    lo = _nu_all_active(Q, valid, lam, beta) - 1.0
    hi = q_max + excess + 1.0

    nu = _bisect(g, lo, hi)
    pos = smooth_pos(nu)
    mass = lam * pos
    probs = mass / jnp.maximum(mass.sum(-1, keepdims=True), EPS)
    V = nu + beta * lam.sum(-1) + (lam * pos**2).sum(-1) / (4.0 * beta)
    support = (probs > 1e-6).sum(-1).astype(jnp.float32)
    return probs, nu, V, support


def gfsn_policy(Q: chex.Array, valid: chex.Array, beta: float, head: str, tau: float):
    """Dispatch. Returns (train_probs, V, support, rollout_probs)."""
    if head != "softplus":
        raise ValueError(f"GFSparseNet only supports head='softplus', got {head!r}")
    probs, _nu, V, supp = softplus_policy(Q, valid, beta, tau)
    return probs, V, supp, probs


def log_probs_as_logits(probs: chex.Array, valid: chex.Array) -> chex.Array:
    """log pi, safe for invalid/zero-probability actions.

    gfnx's rollout takes *logits* and applies masking + softmax, and
    softmax(log pi) == pi, so returning log pi makes the sampler draw from the
    sparse policy exactly. Zeroed actions stay at -inf, i.e. genuinely dead.
    """
    return jnp.where(valid, jnp.log(jnp.maximum(probs, 1e-30)), NEG)
