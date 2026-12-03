"""Optional short physics checks; skip cleanly when optional packages are absent."""

import os

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("mujoco")
pytest.importorskip("imageio")

from src.mujoco_rollouts import ENVIRONMENTS, collect_group, sample_action
from src.policy_gradient import advantages


@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_identical_context_and_independent_reproducible_trajectories(environment: str) -> None:
    first, timestep = collect_group(environment, group_size=3, horizon=8)
    second, _ = collect_group(environment, group_size=3, horizon=8)
    assert timestep > 0
    for rollout, repeated in zip(first, second):
        np.testing.assert_array_equal(rollout.initial_state, first[0].initial_state)
        np.testing.assert_array_equal(rollout.observations[0], first[0].observations[0])
        np.testing.assert_array_equal(rollout.actions, repeated.actions)
        np.testing.assert_array_equal(rollout.observations, repeated.observations)
        np.testing.assert_array_equal(rollout.rewards, repeated.rewards)
        assert rollout.truncated or rollout.terminated
        assert len(rollout.observations) == len(rollout.actions)+1
        assert np.isfinite(rollout.trajectory_score).all()
    assert not np.array_equal(first[0].actions, first[1].actions)
    returns = np.array([trajectory.rewards.sum() for trajectory in first])
    scores = np.stack([trajectory.trajectory_score for trajectory in first])
    centered = np.mean(advantages(returns, "centered")[:, None]*scores, axis=0)
    loo = np.mean(advantages(returns, "loo")[:, None]*scores, axis=0)
    np.testing.assert_allclose(centered, 2/3*loo, atol=1e-12)


@pytest.mark.parametrize("environment,observation,high", [
    ("InvertedPendulum-v5", np.zeros(4), np.array([3.])),
    ("Reacher-v5", np.array([1., 1., 0., 0., .1, .1, 0., 0., .1, .1]), np.ones(2)),
])
def test_bounded_action_and_latent_score(environment: str, observation: np.ndarray, high: np.ndarray) -> None:
    noise_std = 0.2
    seed = 12
    expected_noise = np.random.default_rng(seed).normal(0, noise_std, size=high.shape)
    action, score = sample_action(environment, observation, high, np.random.default_rng(seed), noise_std)
    assert np.all(np.abs(action) < high)
    np.testing.assert_allclose(score, expected_noise/noise_std**2)


@pytest.mark.skipif(os.environ.get("MRP_TEST_RENDER") != "1", reason="Set MRP_TEST_RENDER=1 for the OpenGL smoke test")
@pytest.mark.parametrize("environment", ENVIRONMENTS)
def test_offscreen_rendering(environment: str) -> None:
    trajectories, _ = collect_group(environment, group_size=1, horizon=3, render=True, frame_stride=1)
    frames = trajectories[0].frames
    assert len(frames) >= 2
    assert frames[0].shape == (300, 400, 3)
    assert frames[0].std() > 5
    assert np.any(frames[0] != frames[-1])