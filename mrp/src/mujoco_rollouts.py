"""Optional fixed-policy MuJoCo trajectories; no RL training or benchmark claims."""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import gymnasium as gym
import mujoco
import numpy as np
from numpy.typing import NDArray

from .bandit import FloatArray

ENVIRONMENTS = ("InvertedPendulum-v5", "Reacher-v5")


@dataclass
class Rollout:
    """One independent trajectory, including a score for a latent policy bias."""

    observations: FloatArray
    actions: FloatArray
    rewards: FloatArray
    times: FloatArray
    initial_state: FloatArray
    trajectory_score: FloatArray
    positions: FloatArray
    frames: List[NDArray[np.uint8]]
    terminated: bool
    truncated: bool


def latent_mean(environment: str, observation: FloatArray) -> FloatArray:
    """Return an engineered weak feedback mean, not a learned optimal policy."""
    if environment == "InvertedPendulum-v5":
        return np.array([2.0*observation[1] + 0.3*observation[3]
                         + 0.1*observation[0] + 0.1*observation[2]])
    if environment == "Reacher-v5":
        angles = np.arctan2(observation[2:4], observation[:2])
        target = observation[4:6]
        first_length, second_length = 0.1, 0.11
        elbow_cosine = np.clip((target @ target - first_length**2 - second_length**2)
                               / (2*first_length*second_length), -1.0, 1.0)
        elbow = np.arccos(elbow_cosine)
        shoulder = np.arctan2(target[1], target[0]) - np.arctan2(
            second_length*np.sin(elbow), first_length + second_length*np.cos(elbow))
        error = (np.array([shoulder, elbow])-angles+np.pi) % (2*np.pi)-np.pi
        return 0.35*error - 0.08*observation[6:8]
    raise ValueError(f"unsupported environment: {environment}")


def sample_action(
    environment: str, observation: FloatArray, high: FloatArray,
    rng: np.random.Generator, noise_std: float,
) -> Tuple[FloatArray, FloatArray]:
    """Sample high*tanh(mean+noise); score is for an additive latent mean bias.

    The squashing Jacobian is independent of that bias, so the exact action
    score at bias zero is noise / noise_std**2. No action clipping is used.
    """
    if not np.isfinite(noise_std) or noise_std <= 0:
        raise ValueError("noise_std must be finite and positive")
    mean = latent_mean(environment, observation)
    noise = rng.normal(0.0, noise_std, size=mean.shape)
    return high*np.tanh(mean+noise), noise/noise_std**2


def integration_state(environment: Any) -> FloatArray:
    """Copy the full MuJoCo integration state, not just joint observations."""
    specification = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(environment.model, specification))
    mujoco.mj_getState(environment.model, environment.data, state, specification)
    return state


def collect_group(
    environment: str, group_size: int = 4, horizon: int = 160,
    seed: int = 2201, noise_std: Optional[float] = None,
    render: bool = False, frame_stride: int = 2,
) -> Tuple[List[Rollout], float]:
    """Reset to an identical seeded state; vary only independent policy RNG streams.

    Reacher retains its native 50-step time limit. InvertedPendulum uses the
    requested cap, no larger than the native 1000-step limit. Episodes stop on
    termination or truncation; no post-terminal transitions are collected.
    """
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unsupported environment: {environment}")
    if any(not isinstance(value, int) or value < 1 for value in (group_size, horizon, frame_stride)):
        raise ValueError("group_size, horizon, and frame_stride must be positive integers")
    deviation = noise_std if noise_std is not None else (0.32 if environment == ENVIRONMENTS[0] else 0.12)
    if not np.isfinite(deviation) or deviation <= 0:
        raise ValueError("noise_std must be finite and positive")
    cap = min(horizon, 1000 if environment == ENVIRONMENTS[0] else 50)
    options = {"render_mode": "rgb_array", "width": 400, "height": 300} if render else {}
    if render and environment == "Reacher-v5":
        options["default_camera_config"] = {"distance": 0.6, "elevation": -90.0,
                                             "azimuth": 90.0, "lookat": np.array([0., 0., 0.])}
    env = gym.make(environment, max_episode_steps=cap, **options)
    trajectories: List[Rollout] = []
    child_seeds = np.random.SeedSequence(seed).spawn(group_size)
    try:
        timestep = float(env.unwrapped.dt)
        for child_seed in child_seeds:
            observation, _ = env.reset(seed=seed)
            initial = integration_state(env.unwrapped)
            observations = [np.asarray(observation).copy()]
            times = [float(env.unwrapped.data.time)]
            actions, rewards, positions, frames = [], [], [], []
            total_score = np.zeros(env.action_space.shape)
            rng = np.random.default_rng(child_seed)
            terminated = truncated = False
            for step_index in range(cap):
                if render and step_index % frame_stride == 0:
                    frames.append(np.asarray(env.render()).copy())
                action, score = sample_action(environment, observation, env.action_space.high, rng, deviation)
                observation, reward, terminated, truncated, _ = env.step(action)
                actions.append(action)
                rewards.append(float(reward))
                total_score += score
                observations.append(np.asarray(observation).copy())
                times.append(float(env.unwrapped.data.time))
                if environment == "Reacher-v5":
                    positions.append(np.concatenate([env.unwrapped.get_body_com("fingertip")[:2],
                                                     env.unwrapped.get_body_com("target")[:2]]))
                else:
                    positions.append(np.asarray(observation[:2]).copy())
                if terminated or truncated:
                    break
            if render:
                frames.append(np.asarray(env.render()).copy())
            trajectories.append(Rollout(
                np.asarray(observations), np.asarray(actions), np.asarray(rewards),
                np.asarray(times), initial, total_score, np.asarray(positions), frames,
                bool(terminated), bool(truncated),
            ))
    finally:
        env.close()
    return trajectories, timestep