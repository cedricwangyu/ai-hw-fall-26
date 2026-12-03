"""Actual on-policy categorical optimization using the existing score estimators."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .bandit import CategoricalBandit, FloatArray, probabilities, vector
from .grpo import forward_kl, objective_and_gradient as grpo_objective
from .policy_gradient import METHODS, advantages, estimate
from .ppo import objective_and_gradient as ppo_objective


@dataclass
class TrainingRun:
    """Record exact evaluations before training and after each parameter update."""

    logits: FloatArray
    expected_rewards: FloatArray
    optimal_probabilities: FloatArray
    constant_group_fractions: FloatArray


def train_estimators(
    bandit: CategoricalBandit, initial_logits: ArrayLike, method: str,
    updates: int = 200, batch_size: int = 64, group_size: int = 4,
    learning_rate: float = 0.1, seed: int = 2201,
) -> TrainingRun:
    """Sample a fresh on-policy batch, then take one ascent step per update.

    Each update consumes exactly batch_size rewards, with batch_size/group_size
    groups. No oracle gradient enters updates; exact means are evaluation only.
    All methods reset to the same seed, but actions diverge when policies do.
    """
    for name, value in (("updates", updates), ("batch_size", batch_size), ("group_size", group_size)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if group_size < 2 or batch_size % group_size:
        raise ValueError("group_size must be >= 2 and divide batch_size")
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    current = vector(initial_logits, "initial_logits").copy()
    bandit.expected_reward(current)
    rng = np.random.default_rng(seed)
    history = np.empty((updates+1, current.size))
    rewards = np.empty(updates+1)
    optimal = np.empty(updates+1)
    constant = np.empty(updates)
    best = bandit.rewards == bandit.rewards.max()
    for update in range(updates+1):
        history[update] = current
        rewards[update] = bandit.expected_reward(current)
        optimal[update] = probabilities(current)[best].sum()
        if update == updates:
            break
        actions, outcomes = bandit.sample(current, batch_size//group_size, group_size, rng)
        gradient = estimate(current, actions, outcomes, method).mean(axis=0)
        constant[update] = np.mean(np.all(outcomes == outcomes[:, :1], axis=1))
        current = current + learning_rate*gradient
        if not np.isfinite(current).all():
            raise FloatingPointError("nonfinite policy parameters during training")
    return TrainingRun(history, rewards, optimal, constant)


@dataclass
class ClippedTrainingRun:
    """Actor/critic histories and diagnostics from frozen-batch clipped updates."""

    logits: FloatArray
    expected_rewards: FloatArray
    optimal_probabilities: FloatArray
    reference_kls: FloatArray
    old_policy_kls: FloatArray
    clip_fractions: FloatArray
    value_predictions: FloatArray
    value_losses: FloatArray
    constant_group_fractions: FloatArray


def train_clipped(
    bandit: CategoricalBandit, initial_logits: ArrayLike, algorithm: str,
    updates: int = 200, batch_size: int = 64, group_size: int = 4,
    learning_rate: float = 0.1, seed: int = 2201, epochs: int = 4,
    clip_epsilon: float = 0.2, beta: float = 0.02, critic_learning_rate: float = 0.1,
) -> ClippedTrainingRun:
    """Train a one-step PPO-style actor/critic or a one-token GRPO-style actor.

    PPO freezes R-V_old before fitting its scalar critic by one MSE step. GRPO
    uses frozen group-standardized rewards and no critic. Both use the initial
    policy as a fixed reference with identical exact-forward-KL penalties.
    Reuse each sampled batch for epochs actor steps without resampling rewards.
    """
    for name, value in (("updates", updates), ("batch_size", batch_size),
                        ("group_size", group_size), ("epochs", epochs)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if algorithm not in ("ppo", "grpo"):
        raise ValueError("algorithm must be ppo or grpo")
    if group_size < 2 or batch_size % group_size:
        raise ValueError("group_size must be >= 2 and divide batch_size")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not np.isfinite(critic_learning_rate) or not 0 < critic_learning_rate <= 0.5:
        raise ValueError("critic_learning_rate must be in (0, 0.5]")
    if not np.isfinite(beta) or beta < 0 or not np.isfinite(clip_epsilon) or not 0 < clip_epsilon < 1:
        raise ValueError("require finite beta >= 0 and clip_epsilon in (0, 1)")
    current = vector(initial_logits, "initial_logits").copy()
    bandit.expected_reward(current)
    reference = current.copy()
    rng = np.random.default_rng(seed)
    history = np.empty((updates+1, current.size))
    rewards, optimal, reference_kls = (np.empty(updates+1) for _ in range(3))
    old_kls, clipped, constant = (np.empty(updates) for _ in range(3))
    value_predictions = np.zeros(updates+1)
    value_losses = np.zeros(updates)
    value = 0.0
    best = bandit.rewards == bandit.rewards.max()
    for update in range(updates+1):
        history[update] = current
        rewards[update] = bandit.expected_reward(current)
        optimal[update] = probabilities(current)[best].sum()
        reference_kls[update] = forward_kl(current, reference)[0]
        value_predictions[update] = value
        if update == updates:
            break
        old = current.copy()
        actions, outcomes = bandit.sample(old, batch_size//group_size, group_size, rng)
        fixed_weights = outcomes-value if algorithm == "ppo" else advantages(outcomes, "standardized")
        constant[update] = np.mean(np.all(outcomes == outcomes[:, :1], axis=1))
        for _ in range(epochs):
            if algorithm == "ppo":
                _, gradient = ppo_objective(current, old, actions, fixed_weights, clip_epsilon)
                gradient = gradient-beta*forward_kl(current, reference)[1]
            else:
                _, gradient = grpo_objective(current, old, actions, outcomes, reference, beta, clip_epsilon)
            current = current+learning_rate*gradient
            if not np.isfinite(current).all():
                raise FloatingPointError("nonfinite actor parameters during training")
        ratios = probabilities(current)[actions]/probabilities(old)[actions]
        clipped[update] = np.mean(((fixed_weights >= 0) & (ratios > 1+clip_epsilon))
                                  | ((fixed_weights < 0) & (ratios < 1-clip_epsilon)))
        old_kls[update] = forward_kl(current, old)[0]
        if algorithm == "ppo":
            value_losses[update] = np.mean((outcomes-value)**2)
            value += 2*critic_learning_rate*(float(outcomes.mean())-value)
    return ClippedTrainingRun(history, rewards, optimal, reference_kls, old_kls,
                              clipped, value_predictions, value_losses, constant)