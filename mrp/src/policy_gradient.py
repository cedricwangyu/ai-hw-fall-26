"""Unclipped on-policy estimators; group axes are never mixed across contexts."""

from itertools import product
from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike

from .bandit import CategoricalBandit, FloatArray, IntArray, probabilities, scores

METHODS = ("reinforce", "centered", "loo", "standardized")


def advantages(rewards: ArrayLike, method: str, ddof: int = 0) -> FloatArray:
    """Compute fixed reward weights along the last axis; equal groups map to zero.

    Standardization uses no additive epsilon. ddof=0 is the project default;
    ddof=1 is exposed only to verify the deterministic convention conversion.
    """
    values = np.asarray(rewards, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] == 0 or not np.isfinite(values).all():
        raise ValueError("rewards must have a nonempty finite group axis")
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if method == "reinforce":
        return values.copy()
    centered = values - values.mean(axis=-1, keepdims=True)
    constant = np.all(values == values[..., :1], axis=-1, keepdims=True)
    centered = np.where(constant, 0.0, centered)
    group_size = values.shape[-1]
    if method == "centered":
        return centered
    if group_size < 2:
        raise ValueError("loo and standardized require group_size >= 2")
    if method == "loo":
        return centered * group_size / (group_size - 1)
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    magnitude = np.max(np.abs(centered), axis=-1, keepdims=True)
    scaled = np.divide(centered, magnitude, out=np.zeros_like(centered), where=magnitude > 0)
    scale = np.sqrt(np.sum(scaled**2, axis=-1, keepdims=True) / (group_size - ddof))
    return np.divide(scaled, scale, out=np.zeros_like(scaled), where=scale > 0)


def estimate(logits: ArrayLike, actions: IntArray, rewards: ArrayLike, method: str) -> FloatArray:
    """Average weighted scores within each group, returning one gradient per group."""
    weights = advantages(rewards, method)
    if np.asarray(actions).shape != weights.shape:
        raise ValueError("actions and rewards must have identical shape")
    return np.mean(weights[..., None] * scores(logits, actions), axis=-2)


def enumerate_groups(logits: ArrayLike, rewards: ArrayLike, group_size: int) -> Tuple[IntArray, FloatArray, FloatArray]:
    """Enumerate all ordered deterministic-reward groups for small exact checks."""
    bandit = CategoricalBandit(np.asarray(rewards, dtype=np.float64))
    bandit.expected_reward(logits)
    if group_size < 1 or bandit.rewards.size**group_size > 1_000_000:
        raise ValueError("enumeration requires 1 <= number of groups <= 1000000")
    actions = np.asarray(list(product(range(bandit.rewards.size), repeat=group_size)), dtype=np.int64)
    mass = probabilities(logits)[actions].prod(axis=1)
    return actions, bandit.rewards[actions], mass


def exact_moments(logits: ArrayLike, rewards: ArrayLike, group_size: int, method: str) -> Tuple[FloatArray, FloatArray]:
    """Return exact mean and covariance by summing all ordered groups."""
    actions, outcomes, mass = enumerate_groups(logits, rewards, group_size)
    estimates = estimate(logits, actions, outcomes, method)
    mean = mass @ estimates
    deviations = estimates - mean
    return mean, (deviations.T * mass) @ deviations


def loo_covariance(logits: ArrayLike, rewards: ArrayLike, group_size: int, noise_std: float = 0.0) -> FloatArray:
    """Evaluate the exact iid LOO covariance, including independent reward noise."""
    if not isinstance(group_size, (int, np.integer)) or group_size < 2:
        raise ValueError("group_size must be at least two")
    bandit = CategoricalBandit(np.asarray(rewards, dtype=np.float64), noise_std)
    probs = probabilities(logits)
    centered = bandit.rewards - bandit.expected_reward(logits)
    action_scores = np.eye(probs.size) - probs
    gradient = bandit.exact_gradient(logits)
    score_second = (action_scores.T * probs) @ action_scores
    product_second = (action_scores.T * (probs * (centered**2 + noise_std**2))) @ action_scores
    gradient_outer = np.outer(gradient, gradient)
    reward_variance = float(probs @ centered**2 + noise_std**2)
    return (product_second - gradient_outer) / group_size + (
        reward_variance * score_second + gradient_outer
    ) / (group_size * (group_size - 1))