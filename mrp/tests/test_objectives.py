"""Finite-difference and branch checks for the illustrative optimization objectives."""

from typing import Callable

import numpy as np
import pytest

from src.bandit import FloatArray, probabilities
from src.grpo import forward_kl, objective_and_gradient as grpo_objective, sampled_kl_proxy
from src.policy_gradient import advantages, estimate
from src.ppo import clipped_surrogate, objective_and_gradient as ppo_objective, value_loss


def numerical_gradient(function: Callable[[FloatArray], float], point: FloatArray) -> FloatArray:
    step = 1e-6
    return np.array([(function(point + step*direction) - function(point - step*direction))/(2*step) for direction in np.eye(point.size)])


def test_clipping_is_sign_sensitive() -> None:
    ratios = np.array([1.5, 0.5, 1.5, 0.5])
    weights = np.array([2.0, 2.0, -2.0, -2.0])
    np.testing.assert_allclose(clipped_surrogate(ratios, weights), [2.4, 1.0, -3.0, -1.6])


@pytest.mark.parametrize("use_grpo", [False, True])
def test_objective_gradient_finite_differences(use_grpo: bool) -> None:
    current, old, reference = np.array([0.6, -0.5, 0.2]), np.array([0.0, 0.0, 0.0]), np.array([-0.2, 0.3, 0.1])
    actions = np.array([[0, 1, 2], [2, 1, 0]])
    rewards = np.array([[0.0, 1.0, 4.0], [1.0, 2.0, 3.0]])
    if use_grpo:
        function = lambda point: grpo_objective(point, old, actions, rewards, reference, beta=0.3)
    else:
        weights = advantages(rewards, "loo")
        function = lambda point: ppo_objective(point, old, actions, weights)
    _, gradient = function(current)
    np.testing.assert_allclose(gradient, numerical_gradient(lambda point: function(point)[0], current), atol=1e-9)


def test_initial_surrogate_gradient_matches_score_estimator() -> None:
    logits = np.array([0.1, 0.2, -0.2])
    actions, rewards = np.array([[0, 1, 2, 2]]), np.array([[0.0, 1.0, 4.0, 4.0]])
    _, gradient = grpo_objective(logits, logits.copy(), actions, rewards)
    np.testing.assert_allclose(gradient, estimate(logits, actions, rewards, "standardized").mean(axis=0), atol=1e-14)


def test_exact_kl_and_sampled_value_expectation() -> None:
    logits, reference = np.array([0.1, -0.4, 0.5]), np.array([0.7, 0.1, -0.1])
    divergence, gradient = forward_kl(logits, reference)
    probs, ref_probs = probabilities(logits), probabilities(reference)
    proxy = sampled_kl_proxy(np.log(probs), np.log(ref_probs))
    assert np.all(proxy >= -1e-15)
    np.testing.assert_allclose(probs @ proxy, divergence, atol=1e-14)
    np.testing.assert_allclose(gradient, numerical_gradient(lambda point: forward_kl(point, reference)[0], logits), atol=1e-9)
    np.testing.assert_allclose(forward_kl(logits, logits)[0], 0, atol=1e-14)
    assert not np.isclose(probabilities([0, 0, 0]) @ proxy, divergence)


def test_equal_groups_still_allow_kl_update() -> None:
    current, old, reference = np.array([0.4, -0.2]), np.zeros(2), np.zeros(2)
    actions, rewards = np.array([[0, 1, 0]]), np.ones((1, 3))
    objective, gradient = grpo_objective(current, old, actions, rewards)
    assert objective == 0
    np.testing.assert_array_equal(gradient, np.zeros(2))
    objective, gradient = grpo_objective(current, old, actions, rewards, reference, beta=0.1)
    assert objective < 0
    assert np.linalg.norm(gradient) > 0


def test_value_loss_and_input_guards() -> None:
    assert value_loss([0, 2], [1, 1]) == 1
    with pytest.raises(ValueError):
        clipped_surrogate([1.0], [1.0], -0.1)
    with pytest.raises(ValueError):
        grpo_objective([0, 0], [0, 0], np.array([[0, 1]]), [[0, 1]], beta=0.1)