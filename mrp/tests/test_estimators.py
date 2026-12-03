"""Exact enumeration is the primary guard against statistical implementation errors."""

from math import comb

import numpy as np
import pytest

from src.bandit import CategoricalBandit, probabilities, scores
from src.policy_gradient import METHODS, advantages, enumerate_groups, estimate, exact_moments, loo_covariance

LOGITS = np.log([0.2, 0.3, 0.5])
REWARDS = np.array([0.0, 1.0, 4.0])


def test_exact_gradient_and_score_identity() -> None:
    bandit = CategoricalBandit(REWARDS)
    step = 1e-5
    basis = np.eye(3)
    numerical = np.array([
        (bandit.expected_reward(LOGITS + step * direction) - bandit.expected_reward(LOGITS - step * direction)) / (2 * step)
        for direction in basis
    ])
    np.testing.assert_allclose(bandit.exact_gradient(LOGITS), numerical, atol=1e-10)
    np.testing.assert_allclose(probabilities(LOGITS) @ scores(LOGITS, np.arange(3)), 0, atol=1e-16)


@pytest.mark.parametrize("group_size", [2, 3, 4, 5])
def test_exact_baseline_mean_and_covariance(group_size: int) -> None:
    target = CategoricalBandit(REWARDS).exact_gradient(LOGITS)
    centered_mean, centered_cov = exact_moments(LOGITS, REWARDS, group_size, "centered")
    loo_mean, loo_cov = exact_moments(LOGITS, REWARDS, group_size, "loo")
    reinforce_mean, _ = exact_moments(LOGITS, REWARDS, group_size, "reinforce")
    factor = (group_size - 1) / group_size
    np.testing.assert_allclose(reinforce_mean, target, atol=1e-14)
    np.testing.assert_allclose(centered_mean, factor * target, atol=1e-14)
    np.testing.assert_allclose(loo_mean, target, atol=1e-14)
    np.testing.assert_allclose(loo_cov, loo_covariance(LOGITS, REWARDS, group_size), atol=1e-14)
    np.testing.assert_allclose(centered_cov, factor**2 * loo_cov, atol=1e-14)
    actions, outcomes, _ = enumerate_groups(LOGITS, REWARDS, group_size)
    np.testing.assert_allclose(estimate(LOGITS, actions, outcomes, "centered"), factor * estimate(LOGITS, actions, outcomes, "loo"), atol=1e-14)


def test_standardization_changes_expected_direction() -> None:
    mean, _ = exact_moments(LOGITS, REWARDS, 2, "standardized")
    np.testing.assert_allclose(mean, [-0.16, -0.09, 0.25], atol=1e-14)
    target = CategoricalBandit(REWARDS).exact_gradient(LOGITS)
    assert np.linalg.norm(np.cross(mean, target)) > 0.01


@pytest.mark.parametrize("group_size", [2, 3, 5])
def test_binary_standardized_exact_formula(group_size: int) -> None:
    rewards = np.array([0.0, 0.0, 1.0])
    success = probabilities(LOGITS)[2]
    factor = sum(
        comb(group_size, count) * success**count * (1-success)**(group_size-count) * np.sqrt(count * (group_size-count))
        for count in range(group_size + 1)
    ) / (group_size * success * (1-success))
    mean, _ = exact_moments(LOGITS, rewards, group_size, "standardized")
    np.testing.assert_allclose(mean, factor * CategoricalBandit(rewards).exact_gradient(LOGITS), atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_constant_groups(method: str) -> None:
    values = np.full((2, 4), 0.1)
    result = advantages(values, method)
    np.testing.assert_array_equal(result, values if method == "reinforce" else np.zeros_like(values))


def test_ddof_and_affine_reward_properties() -> None:
    rewards = np.array([[0.0, 1.0, 4.0], [1.0, 1.0, 1.0]])
    np.testing.assert_allclose(advantages(rewards, "standardized", 1), np.sqrt(2/3) * advantages(rewards, "standardized"))
    np.testing.assert_allclose(advantages(7 * rewards + 3, "standardized"), advantages(rewards, "standardized"))
    np.testing.assert_allclose(advantages(-rewards, "standardized"), -advantages(rewards, "standardized"))


def test_noisy_reward_sampling_reproducibility() -> None:
    bandit = CategoricalBandit(REWARDS, noise_std=0.5)
    first = bandit.sample(LOGITS, 3, 4, np.random.default_rng(42))
    second = bandit.sample(LOGITS, 3, 4, np.random.default_rng(42))
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)


def test_equal_group_event_is_not_a_constant_reward_distribution() -> None:
    success = 0.3
    logits = np.log([1-success, success])
    actions, rewards, mass = enumerate_groups(logits, [0.0, 1.0], 2)
    event = np.all(rewards == rewards[:, :1], axis=1)
    estimates = estimate(logits, actions, rewards, "reinforce")
    conditional_success_gradient = float(mass[event] @ estimates[event, 1] / mass[event].sum())
    expected = success**2 * (1-success) / (success**2 + (1-success)**2)
    np.testing.assert_allclose(conditional_success_gradient, expected, atol=1e-14)
    assert conditional_success_gradient > 0
    mean, _ = exact_moments(logits, [0.1, 0.1], 2, "reinforce")
    np.testing.assert_allclose(mean, 0, atol=1e-14)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_extreme_reward_scale(scale: float) -> None:
    np.testing.assert_allclose(advantages(scale * REWARDS, "standardized"), advantages(REWARDS, "standardized"), atol=1e-14)


@pytest.mark.parametrize("group_size", [2.5, np.nan, np.inf])
def test_covariance_rejects_noninteger_sizes(group_size: float) -> None:
    with pytest.raises(ValueError):
        loo_covariance(LOGITS, REWARDS, group_size)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        advantages([1.0], "loo")
    with pytest.raises(ValueError):
        advantages([1.0, np.nan], "centered")
    with pytest.raises(ValueError):
        advantages([1.0, 2.0], "unknown")
    with pytest.raises(ValueError):
        probabilities([np.inf])
    with pytest.raises(ValueError):
        scores(LOGITS, np.array([-1]))