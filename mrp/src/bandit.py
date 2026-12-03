"""Categorical bandits with exact softmax-logit policy gradients."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def vector(value: ArrayLike, name: str) -> FloatArray:
    """Convert a finite, nonempty one-dimensional numerical input."""
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return result


def probabilities(logits: ArrayLike) -> FloatArray:
    """Return a numerically stable categorical probability vector."""
    values = vector(logits, "logits")
    weights = np.exp(values - values.max())
    return weights / weights.sum()


def scores(logits: ArrayLike, actions: IntArray) -> FloatArray:
    """Return grad_log_pi = one_hot(action) - pi, preserving batch axes."""
    probs = probabilities(logits)
    indices = np.asarray(actions)
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("actions must be integer indices")
    if np.any(indices < 0) or np.any(indices >= probs.size):
        raise ValueError("action index out of range")
    return np.eye(probs.size)[indices] - probs


@dataclass(frozen=True)
class CategoricalBandit:
    """One-step actions with deterministic reward means and optional Gaussian noise."""

    rewards: FloatArray
    noise_std: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "rewards", vector(self.rewards, "rewards").copy())
        if not np.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be finite and nonnegative")

    def expected_reward(self, logits: ArrayLike) -> float:
        """Compute the exact expected outcome reward."""
        probs = probabilities(logits)
        if probs.shape != self.rewards.shape:
            raise ValueError("logits and rewards must have identical shape")
        return float(probs @ self.rewards)

    def exact_gradient(self, logits: ArrayLike) -> FloatArray:
        """Compute the expected-reward gradient with respect to logits."""
        return probabilities(logits) * (self.rewards - self.expected_reward(logits))

    def sample(
        self, logits: ArrayLike, groups: int, group_size: int, rng: np.random.Generator
    ) -> Tuple[IntArray, FloatArray]:
        """Draw independent groups, each containing iid action/reward pairs."""
        self.expected_reward(logits)
        if groups < 1 or group_size < 1:
            raise ValueError("groups and group_size must be positive")
        actions = rng.choice(self.rewards.size, size=(groups, group_size), p=probabilities(logits))
        outcomes = self.rewards[actions].copy()
        if self.noise_std:
            outcomes += rng.normal(0.0, self.noise_std, size=actions.shape)
        return actions, outcomes