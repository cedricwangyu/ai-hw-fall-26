"""Real MuJoCo PPO and grouped-outcome continuous-control policy training."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import DiagGaussianDistribution
import torch
from torch import nn

from .mujoco_rollouts import ENVIRONMENTS, integration_state
from .policy_gradient import advantages


def make_environment(environment: str, render: bool = False) -> Any:
    """Use native rewards; cap Pendulum at 200 steps and keep Reacher at 50."""
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unsupported environment: {environment}")
    options: Dict[str, Any] = {}
    if render:
        options = {"render_mode": "rgb_array", "width": 400, "height": 300}
        if environment == "Reacher-v5":
            options["default_camera_config"] = {"distance": .6, "elevation": -90.,
                                                 "azimuth": 90., "lookat": np.zeros(3)}
    return gym.make(environment, max_episode_steps=200 if environment == ENVIRONMENTS[0] else 50, **options)


def make_ppo(env: Any, seed: int, n_steps: int = 512) -> PPO:
    """Construct the established SB3 PPO baseline with an actually learned critic."""
    return PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=n_steps,
               batch_size=64, n_epochs=5, gamma=.99, gae_lambda=.95,
               clip_range=.2, ent_coef=0., vf_coef=.5, max_grad_norm=.5,
               target_kl=.03, seed=seed, device="cpu", verbose=0,
               policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]},
                              "activation_fn": nn.Tanh, "log_std_init": -.5})


class GroupActor(nn.Module):
    """Gaussian MLP actor with no value network or learned baseline."""

    def __init__(self, observation_size: int, low: np.ndarray, high: np.ndarray) -> None:
        super().__init__()
        self.observation_size = observation_size
        self.network = nn.Sequential(nn.Linear(observation_size, 64), nn.Tanh(),
                                     nn.Linear(64, 64), nn.Tanh())
        self.action_net = nn.Linear(64, len(high))
        self.log_std = nn.Parameter(torch.full((len(high),), -.5))
        self.register_buffer("low", torch.as_tensor(low, dtype=torch.float32))
        self.register_buffer("high", torch.as_tensor(high, dtype=torch.float32))

    @classmethod
    def from_ppo(cls, model: PPO) -> "GroupActor":
        """Copy the exact initial PPO actor, discarding the critic completely."""
        with torch.random.fork_rng():
            actor = cls(model.observation_space.shape[0], model.action_space.low, model.action_space.high)
        actor.network = deepcopy(model.policy.mlp_extractor.policy_net)
        actor.action_net = deepcopy(model.policy.action_net)
        actor.log_std = nn.Parameter(model.policy.log_std.detach().clone())
        return actor

    def distribution(self, observations: torch.Tensor) -> DiagGaussianDistribution:
        """Use SB3's tested independent Gaussian density for latent actions."""
        means = self.action_net(self.network(observations))
        return DiagGaussianDistribution(means.shape[-1]).proba_distribution(means, self.log_std)

    def predict(self, observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, None]:
        """Match the SB3 prediction interface and clip only executed actions."""
        with torch.no_grad():
            inputs = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
            latent = self.distribution(inputs).get_actions(deterministic=deterministic)[0]
            action = torch.maximum(self.low, torch.minimum(self.high, latent))
        return action.numpy(), None

    def save(self, path: Path, metadata: Dict[str, Any], optimizer: Optional[Any] = None) -> None:
        """Store learned actor tensors and optional optimizer state, not just metrics."""
        torch.save({"state_dict": self.state_dict(), "observation_size": self.observation_size,
                    "low": self.low.tolist(), "high": self.high.tolist(), "metadata": metadata,
                    "optimizer": optimizer.state_dict() if optimizer is not None else {}}, path)

    @classmethod
    def load(cls, path: Path) -> "GroupActor":
        """Restore an actor using the tensor-only safe checkpoint loader."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        actor = cls(payload["observation_size"], np.array(payload["low"]), np.array(payload["high"]))
        actor.load_state_dict(payload["state_dict"])
        actor.eval()
        return actor


@dataclass
class Episode:
    """One complete response trajectory under the frozen rollout policy."""

    observations: np.ndarray
    latent_actions: np.ndarray
    old_log_probabilities: np.ndarray
    rewards: np.ndarray
    initial_state: np.ndarray
    terminated: bool
    truncated: bool


def collect_same_state_group(
    env: Any, actor: GroupActor, context_seed: int, group_size: int, remaining: int,
) -> Tuple[List[Episode], int]:
    """Sample independent policy noise from identical full reset states.

    Consume at most remaining environment transitions. If the budget interrupts
    a group, return no training group; never treat a partial trajectory as a
    completed native return. Its consumed transitions still count in the budget.
    """
    if group_size < 2 or remaining < 1:
        raise ValueError("require group_size >= 2 and a positive remaining budget")
    consumed = 0
    episodes = []
    for _ in range(group_size):
        if consumed >= remaining:
            return [], consumed
        observation, _ = env.reset(seed=context_seed)
        initial = integration_state(env.unwrapped)
        if episodes:
            np.testing.assert_array_equal(initial, episodes[0].initial_state)
        observations, actions, log_probabilities, rewards = [], [], [], []
        terminated = truncated = False
        while not (terminated or truncated):
            if consumed >= remaining:
                return [], consumed
            with torch.no_grad():
                inputs = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
                distribution = actor.distribution(inputs)
                latent = distribution.sample()
                log_probability = distribution.log_prob(latent)
            observations.append(np.asarray(observation).copy())
            actions.append(latent[0].numpy().copy())
            log_probabilities.append(float(log_probability.item()))
            executed = np.clip(actions[-1], env.action_space.low, env.action_space.high)
            observation, reward, terminated, truncated, _ = env.step(executed)
            rewards.append(float(reward))
            consumed += 1
        episodes.append(Episode(np.asarray(observations, dtype=np.float32),
                                np.asarray(actions, dtype=np.float32),
                                np.asarray(log_probabilities, dtype=np.float32), np.asarray(rewards),
                                initial, bool(terminated), bool(truncated)))
    return episodes, consumed


def optimize_group_batch(
    actor: GroupActor, optimizer: Any, episodes: List[Episode], weights: np.ndarray,
    epochs: int = 5, minibatch_size: int = 256,
) -> Dict[str, float]:
    """Optimize the response-length-averaged clipped outcome objective, without KL.

    Give each complete trajectory equal mass regardless of its length. Minibatch
    scaling estimates the same full-batch weighted objective, not token weighting.
    """
    observations = torch.as_tensor(np.concatenate([episode.observations for episode in episodes]))
    actions = torch.as_tensor(np.concatenate([episode.latent_actions for episode in episodes]))
    old_logs = torch.as_tensor(np.concatenate([episode.old_log_probabilities for episode in episodes]))
    fixed_weights = torch.as_tensor(np.concatenate([np.full(len(episode.rewards), weight)
                                                    for episode, weight in zip(episodes, weights)]), dtype=torch.float32)
    mass = torch.as_tensor(np.concatenate([np.full(len(episode.rewards), 1/(len(episodes)*len(episode.rewards)))
                                          for episode in episodes]), dtype=torch.float32)
    with torch.no_grad():
        np.testing.assert_allclose(actor.distribution(observations).log_prob(actions).numpy(), old_logs.numpy(), rtol=2e-5, atol=2e-5)
    parameters_before = torch.cat([parameter.detach().flatten() for parameter in actor.parameters()])
    count = len(observations)
    last_loss = 0.0
    stop = False
    for _ in range(epochs):
        for indices in torch.randperm(count).split(minibatch_size):
            distribution = actor.distribution(observations[indices])
            new_logs = distribution.log_prob(actions[indices])
            log_ratio = new_logs-old_logs[indices]
            ratios = log_ratio.exp()
            terms = torch.minimum(ratios*fixed_weights[indices], torch.clamp(ratios, .8, 1.2)*fixed_weights[indices])
            loss = -(terms*mass[indices]).sum()*count/len(indices)
            with torch.no_grad():
                approximate_kl = ((ratios-1)-log_ratio).mean()
                if approximate_kl > .045:
                    stop = True
                    break
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite grouped policy loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), .5)
            optimizer.step()
            last_loss = float(loss.detach())
        if stop:
            break
    with torch.no_grad():
        log_ratio = actor.distribution(observations).log_prob(actions)-old_logs
        ratios = log_ratio.exp()
        delta = torch.cat([parameter.detach().flatten() for parameter in actor.parameters()])-parameters_before
        return {"actor_parameter_delta": float(torch.linalg.vector_norm(delta)),
                "loss": last_loss, "approximate_old_kl": float((((ratios-1)-log_ratio)*mass).sum()),
                "ratio_outside_clip_fraction": float(((ratios < .8) | (ratios > 1.2)).float().mean()),
                "early_stopped": float(stop), "training_episodes": float(len(episodes))}


def train_group_actor(
    env: Any, actor: GroupActor, steps: int, seed: int,
    on_progress: Optional[Callable[[int, GroupActor], None]] = None,
    group_size: int = 4, groups_per_batch: int = 4, epochs: int = 5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Any]:
    """Actually learn from MuJoCo outcomes; cap total interactions exactly."""
    if steps < 1 or group_size < 2 or groups_per_batch < 1:
        raise ValueError("invalid training budget or group configuration")
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4, eps=1e-5)
    context_rng = np.random.default_rng(seed+100000)
    consumed, group_index = 0, 0
    updates, episode_rows = [], []
    dropped = 0
    while consumed < steps:
        batch, batch_weights = [], []
        for _ in range(groups_per_batch):
            if consumed >= steps:
                break
            context_seed = int(context_rng.integers(0, 2**31-1))
            group, used = collect_same_state_group(env, actor, context_seed, group_size, steps-consumed)
            consumed += used
            if not group:
                dropped += used
                break
            returns = np.array([episode.rewards.sum() for episode in group])
            group_weights = advantages(returns, "standardized")
            batch.extend(group)
            batch_weights.extend(group_weights)
            for member, (episode, weight) in enumerate(zip(group, group_weights)):
                episode_rows.append({"group": group_index, "member": member, "context_seed": context_seed,
                                     "steps": len(episode.rewards), "return": float(episode.rewards.sum()),
                                     "advantage": float(weight), "terminated": episode.terminated,
                                     "truncated": episode.truncated, "identical_full_initial_state": True,
                                     "initial_state_sha256": hashlib.sha256(episode.initial_state.tobytes()).hexdigest()})
            group_index += 1
        if batch:
            metrics = optimize_group_batch(actor, optimizer, batch, np.asarray(batch_weights), epochs=epochs)
            metrics.update({"environment_steps": consumed, "discarded_incomplete_group_steps": dropped,
                            "mean_batch_return": float(np.mean([episode.rewards.sum() for episode in batch])),
                            "zero_advantage_fraction": float(np.mean(np.asarray(batch_weights) == 0))})
            updates.append(metrics)
        if on_progress is not None:
            on_progress(consumed, actor)
    return updates, episode_rows, optimizer


def evaluate_policy(policy: Any, environment: str, seeds: List[int]) -> List[Dict[str, Any]]:
    """Evaluate deterministic actions on held-out reset seeds, without training."""
    env = make_environment(environment)
    records = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            reward_sum, length = 0.0, 0
            terminated = truncated = False
            final_distance = None
            while not (terminated or truncated):
                action, _ = policy.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                reward_sum += float(reward)
                length += 1
                if environment == "Reacher-v5":
                    final_distance = float(np.linalg.norm(observation[8:10]))
            records.append({"evaluation_seed": seed, "return": reward_sum, "length": length,
                            "terminated": bool(terminated), "truncated": bool(truncated),
                            "final_distance": final_distance})
    finally:
        env.close()
    return records