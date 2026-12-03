"""Behavior checks for real sampled-gradient parameter updates."""

import numpy as np
import pytest

from src.bandit import CategoricalBandit
from src.policy_gradient import estimate
from src.training import train_clipped, train_estimators


def test_one_step_is_the_sampled_gradient_update() -> None:
    bandit = CategoricalBandit(np.array([0., 1., 4.]), noise_std=0.7)
    initial = np.log([.2, .3, .5])
    actions, rewards = bandit.sample(initial, 16, 4, np.random.default_rng(42))
    expected = initial + .1*estimate(initial, actions, rewards, "loo").mean(axis=0)
    result = train_estimators(bandit, initial, "loo", updates=1, seed=42)
    np.testing.assert_array_equal(result.logits[1], expected)
    np.testing.assert_array_equal(initial, np.log([.2, .3, .5]))
    assert result.expected_rewards[1] == bandit.expected_reward(expected)


@pytest.mark.parametrize("group_size", [2, 4, 8])
def test_compensated_centering_matches_loo_training(group_size: int) -> None:
    bandit = CategoricalBandit(np.array([0., 1., 4.]))
    initial = np.zeros(3)
    loo = train_estimators(bandit, initial, "loo", updates=50, group_size=group_size)
    centered = train_estimators(bandit, initial, "centered", updates=50,
                                group_size=group_size, learning_rate=.1*group_size/(group_size-1))
    np.testing.assert_allclose(centered.logits, loo.logits, atol=1e-13, rtol=1e-13)


def test_training_is_reproducible_and_improves_reward() -> None:
    bandit = CategoricalBandit(np.array([0., 1., 4.]))
    first = train_estimators(bandit, np.zeros(3), "loo")
    second = train_estimators(bandit, np.zeros(3), "loo")
    np.testing.assert_array_equal(first.logits, second.logits)
    assert first.expected_rewards[-1] > first.expected_rewards[0]+1
    assert first.optimal_probabilities[-1] > .9
    constant = train_estimators(CategoricalBandit(np.ones(3)), np.zeros(3), "standardized", updates=5)
    np.testing.assert_array_equal(constant.logits, np.zeros((6, 3)))


@pytest.mark.parametrize("options", [
    {"updates": 0}, {"batch_size": 7}, {"group_size": 1},
    {"learning_rate": 0.}, {"learning_rate": np.nan}, {"method": "unknown"},
])
def test_invalid_training_configuration(options: dict) -> None:
    arguments = {"method": "loo", **options}
    with pytest.raises(ValueError):
        train_estimators(CategoricalBandit(np.array([0., 1.])), np.zeros(2), **arguments)


@pytest.mark.parametrize("algorithm", ["ppo", "grpo"])
def test_clipped_loop_uses_frozen_old_policy_and_weights(algorithm: str) -> None:
    from src.grpo import forward_kl, objective_and_gradient as grpo_objective
    from src.ppo import objective_and_gradient as ppo_objective

    bandit = CategoricalBandit(np.array([0., 1., 4.]))
    initial = np.zeros(3)
    actions, rewards = bandit.sample(initial, 16, 4, np.random.default_rng(42))
    expected = initial.copy()
    for _ in range(4):
        if algorithm == "ppo":
            gradient = ppo_objective(expected, initial, actions, rewards)[1]
            gradient -= .02*forward_kl(expected, initial)[1]
        else:
            gradient = grpo_objective(expected, initial, actions, rewards, initial, .02)[1]
        expected += .1*gradient
    result = train_clipped(bandit, initial, algorithm, updates=1, seed=42)
    np.testing.assert_array_equal(result.logits[1], expected)
    expected_value = .2*rewards.mean() if algorithm == "ppo" else 0.
    assert result.value_predictions[1] == pytest.approx(expected_value)
    assert result.old_policy_kls[0] == pytest.approx(forward_kl(expected, initial)[0])


@pytest.mark.parametrize("algorithm", ["ppo", "grpo"])
def test_clipped_training_learns_and_is_repeatable(algorithm: str) -> None:
    bandit = CategoricalBandit(np.array([0., 1., 4.]))
    first = train_clipped(bandit, np.zeros(3), algorithm, updates=80)
    second = train_clipped(bandit, np.zeros(3), algorithm, updates=80)
    np.testing.assert_array_equal(first.logits, second.logits)
    assert first.expected_rewards[-1] > first.expected_rewards[0]+1
    assert np.all((first.clip_fractions >= 0) & (first.clip_fractions <= 1))
    if algorithm == "ppo":
        assert first.value_predictions[-1] > 1
    else:
        np.testing.assert_array_equal(first.value_predictions, np.zeros(81))


@pytest.mark.parametrize("options", [{"epochs": 0}, {"algorithm": "other"}, {"beta": -1}, {"clip_epsilon": 1}, {"critic_learning_rate": 2}])
def test_invalid_clipped_configuration(options: dict) -> None:
    arguments = {"algorithm": "ppo", **options}
    with pytest.raises(ValueError):
        train_clipped(CategoricalBandit(np.array([0., 1.])), np.zeros(2), **arguments)


def test_training_experiment_exports_all_seeds_and_configurations(tmp_path) -> None:
    import json

    from experiments.train_bandit import run
    from scripts.validate_training import validate

    run(tmp_path, seeds=2, updates=3)
    result = validate(tmp_path)
    assert result["training_runs"] == 154
    assert result["equal_reward_budgets"]
    metadata = json.loads((tmp_path / "summary.json").read_text())
    assert metadata["reward_samples_per_run"] == 192
    assert (tmp_path / "learning_curves.pdf").is_file()
    assert (tmp_path / "training_diagnostics.png").is_file()