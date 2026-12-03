"""Illustrative categorical PPO surrogate, not a full actor-critic trainer."""

from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike

from .bandit import FloatArray, IntArray, probabilities, scores


def clipped_surrogate(ratios: ArrayLike, weights: ArrayLike, clip_epsilon: float = 0.2) -> FloatArray:
    """Return PPO's sign-sensitive pessimistic surrogate elementwise."""
    ratio = np.asarray(ratios, dtype=np.float64)
    advantage = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(clip_epsilon) or not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be in (0, 1)")
    if ratio.shape != advantage.shape or ratio.size == 0:
        raise ValueError("ratios and weights must have identical nonempty shapes")
    if not np.isfinite(ratio).all() or not np.isfinite(advantage).all() or np.any(ratio <= 0):
        raise ValueError("ratios must be positive and all inputs must be finite")
    return np.minimum(ratio * advantage, np.clip(ratio, 1-clip_epsilon, 1+clip_epsilon) * advantage)


def objective_and_gradient(
    logits: ArrayLike, old_logits: ArrayLike, actions: IntArray,
    fixed_advantages: ArrayLike, clip_epsilon: float = 0.2,
) -> Tuple[float, FloatArray]:
    """Return the maximization objective and logit gradient with frozen batch data.

    At clipping kinks this chooses the active-branch derivative; finite-difference
    checks should avoid these nondifferentiable points. All responses have one token.
    """
    probs, old_probs = probabilities(logits), probabilities(old_logits)
    if probs.shape != old_probs.shape:
        raise ValueError("current and old policy shapes must match")
    action_scores = scores(logits, actions)
    weights = np.asarray(fixed_advantages, dtype=np.float64)
    if np.asarray(actions).shape != weights.shape:
        raise ValueError("actions and fixed_advantages must have identical shapes")
    if np.any(old_probs <= 0):
        raise ValueError("old policy must have strictly positive support")
    ratios = probs[actions] / old_probs[actions]
    terms = clipped_surrogate(ratios, weights, clip_epsilon)
    active = ((weights >= 0) & (ratios <= 1+clip_epsilon)) | ((weights < 0) & (ratios >= 1-clip_epsilon))
    contributions = (active * ratios * weights)[..., None] * action_scores
    gradient = contributions.reshape(-1, probs.size).mean(axis=0)
    return float(terms.mean()), gradient


def value_loss(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Return mean squared value error; no critic is fitted by this illustration."""
    predicted, target = np.asarray(predictions, dtype=float), np.asarray(targets, dtype=float)
    if predicted.shape != target.shape or predicted.size == 0:
        raise ValueError("predictions and targets must have matching nonempty shape")
    if not np.isfinite(predicted).all() or not np.isfinite(target).all():
        raise ValueError("value inputs must be finite")
    return float(np.mean((predicted-target)**2))