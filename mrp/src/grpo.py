"""One-token GRPO-style surrogate using exact KL instead of a sampled KL proxy."""

from typing import Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from .bandit import FloatArray, IntArray, probabilities, vector
from .policy_gradient import advantages
from .ppo import objective_and_gradient as ppo_objective


def forward_kl(logits: ArrayLike, reference_logits: ArrayLike) -> Tuple[float, FloatArray]:
    """Compute exact KL(pi_current || pi_reference) and its softmax-logit gradient."""
    current, reference = vector(logits, "logits"), vector(reference_logits, "reference_logits")
    if current.shape != reference.shape:
        raise ValueError("current and reference policy shapes must match")
    current_shift, reference_shift = current-current.max(), reference-reference.max()
    log_current = current_shift - np.log(np.exp(current_shift).sum())
    log_reference = reference_shift - np.log(np.exp(reference_shift).sum())
    probs = probabilities(current)
    log_ratio = log_current-log_reference
    divergence = float(probs @ log_ratio)
    return divergence, probs * (log_ratio-divergence)


def sampled_kl_proxy(log_current: ArrayLike, log_reference: ArrayLike) -> FloatArray:
    """Return exp(log_ref-log_current) - (log_ref-log_current) - 1.

    Its value expectation is forward KL only under current-policy sampling.
    Differentiating a fixed-sample proxy does not differentiate its sampling law.
    """
    current, reference = np.asarray(log_current, dtype=float), np.asarray(log_reference, dtype=float)
    if current.shape != reference.shape or not np.isfinite(current).all() or not np.isfinite(reference).all():
        raise ValueError("log probabilities must have matching shapes and be finite")
    difference = reference-current
    return np.expm1(difference)-difference


def objective_and_gradient(
    logits: ArrayLike, old_logits: ArrayLike, actions: IntArray, rewards: ArrayLike,
    reference_logits: Optional[ArrayLike] = None, beta: float = 0.0, clip_epsilon: float = 0.2,
) -> Tuple[float, FloatArray]:
    """Maximize mean clipped group-standardized reward minus optional exact KL.

    The last batch axis is the response group. The reward weights, old policy,
    and reference policy are held fixed while differentiating current logits.
    """
    if not np.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    if beta and reference_logits is None:
        raise ValueError("positive beta requires a reference policy")
    weights = advantages(rewards, "standardized")
    objective, gradient = ppo_objective(logits, old_logits, actions, weights, clip_epsilon)
    if beta:
        divergence, kl_gradient = forward_kl(logits, reference_logits)
        objective -= beta * divergence
        gradient -= beta * kl_gradient
    return objective, gradient