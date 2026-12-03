"""Short real-physics tests of learned actors, context grouping, and checkpoints."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")
pytest.importorskip("mujoco")

from src.mujoco_training import Episode, GroupActor, collect_same_state_group, make_environment, make_ppo, optimize_group_batch, train_group_actor


@pytest.mark.parametrize("environment", ["InvertedPendulum-v5", "Reacher-v5"])
def test_group_actor_matches_initial_ppo_and_collects_same_context(environment: str) -> None:
    torch.set_num_threads(1)
    env = make_environment(environment)
    try:
        model = make_ppo(env, 2201, n_steps=64)
        actor = GroupActor.from_ppo(model)
        observation, _ = env.reset(seed=70001)
        np.testing.assert_array_equal(actor.predict(observation)[0], model.predict(observation, deterministic=True)[0])
        group, consumed = collect_same_state_group(env, actor, 70001, 4, 5000)
        assert len(group) == 4
        assert consumed == sum(len(episode.rewards) for episode in group)
        for episode in group:
            np.testing.assert_array_equal(episode.initial_state, group[0].initial_state)
            assert episode.terminated or episode.truncated
        assert not np.array_equal(group[0].latent_actions, group[1].latent_actions)
        assert not any("value" in key for key in actor.state_dict())
    finally:
        env.close()


def test_incomplete_group_is_not_used_as_full_return() -> None:
    env = make_environment("Reacher-v5")
    try:
        actor = GroupActor.from_ppo(make_ppo(env, 2201, n_steps=64))
        episodes, consumed = collect_same_state_group(env, actor, 70001, 4, 51)
        assert consumed == 51
        assert not episodes
    finally:
        env.close()


def test_group_training_changes_actor_and_checkpoint_round_trip(tmp_path) -> None:
    torch.set_num_threads(1)
    env = make_environment("Reacher-v5")
    try:
        actor = GroupActor.from_ppo(make_ppo(env, 2201, n_steps=64))
        initial = torch.cat([parameter.detach().flatten() for parameter in actor.parameters()]).clone()
        updates, episodes, optimizer = train_group_actor(env, actor, steps=800, seed=2201, groups_per_batch=1, epochs=2)
        final = torch.cat([parameter.detach().flatten() for parameter in actor.parameters()])
        assert not torch.equal(initial, final)
        assert any(row["actor_parameter_delta"] > 0 for row in updates)
        assert len(episodes) == 16
        checkpoint = tmp_path / "actor.pt"
        actor.save(checkpoint, {"environment": "Reacher-v5"}, optimizer)
        restored = GroupActor.load(checkpoint)
        observation, _ = env.reset(seed=70001)
        np.testing.assert_array_equal(actor.predict(observation)[0], restored.predict(observation)[0])
        assert updates[-1]["environment_steps"] == 800
    finally:
        env.close()


def test_standard_ppo_actually_updates_actor_and_critic(tmp_path) -> None:
    torch.set_num_threads(1)
    env = make_environment("Reacher-v5")
    try:
        model = make_ppo(env, 2201, n_steps=64)
        actor_initial = model.policy.action_net.weight.detach().clone()
        critic_initial = model.policy.value_net.weight.detach().clone()
        model.learn(total_timesteps=128)
        assert not torch.equal(actor_initial, model.policy.action_net.weight)
        assert not torch.equal(critic_initial, model.policy.value_net.weight)
        checkpoint = tmp_path / "ppo.zip"
        model.save(checkpoint)
        restored = type(model).load(checkpoint, device="cpu")
        observation, _ = env.reset(seed=70001)
        np.testing.assert_array_equal(model.predict(observation, deterministic=True)[0], restored.predict(observation, deterministic=True)[0])
    finally:
        env.close()


def test_variable_length_objective_gives_each_trajectory_equal_mass() -> None:
    torch.manual_seed(12)
    actor = GroupActor(4, np.array([-3.]), np.array([3.]))
    episodes = []
    for length in (1, 3):
        observations = torch.zeros((length, 4))
        actions = torch.zeros((length, 1))
        with torch.no_grad():
            old_logs = actor.distribution(observations).log_prob(actions).numpy()
        episodes.append(Episode(observations.numpy(), actions.numpy(), old_logs,
                                np.ones(length), np.zeros(2), False, True))
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.)
    result = optimize_group_batch(actor, optimizer, episodes, np.array([2., -.5]), epochs=1)
    assert result["loss"] == pytest.approx(-.75)
    assert result["actor_parameter_delta"] == 0