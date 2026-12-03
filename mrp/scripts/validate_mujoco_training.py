"""Reload learned MuJoCo policies, replay evaluations, and verify training evidence."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any, Dict

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from stable_baselines3 import PPO
import torch

from experiments.train_mujoco import DEVELOPMENT_SEEDS, SLUGS, TEST_SEEDS, digest, parameters
from src.mujoco_training import GroupActor, evaluate_policy
from src.policy_gradient import advantages

ROOT = Path(__file__).resolve().parents[1]


def load_csv(path: Path) -> list:
    with path.open(encoding="ascii", newline="") as stream:
        return list(csv.DictReader(stream))


def validate(directory: Path, reproduce: bool = False) -> Dict[str, Any]:
    """Re-evaluate every initial/final model instead of trusting reported rewards."""
    torch.set_num_threads(1)
    summary = json.loads((directory / "summary.json").read_text(encoding="ascii"))
    evaluations = load_csv(directory / "evaluations.csv")
    assert len(summary["runs"]) == len(summary["training_seeds"])*4
    assert len(evaluations) == len(summary["runs"])*len(TEST_SEEDS)*2
    assert set(TEST_SEEDS).isdisjoint(DEVELOPMENT_SEEDS)
    checkpoint_count = 0
    grouped_episode_count = 0
    for record in summary["runs"]:
        environment, algorithm, seed = record["environment"], record["algorithm"], record["training_seed"]
        target = directory / SLUGS[environment] / f"seed_{seed}"
        assert record["training_environment_steps"] == summary["training_steps_per_run"]
        assert record["actor_parameter_delta_l2"] > 0
        initial_parameters = None
        for stage, checkpoint_stage in (("before", "initial"), ("after", "final")):
            path = target / (f"ppo_{checkpoint_stage}.zip" if algorithm == "ppo" else f"grouped_{checkpoint_stage}.pt")
            policy = PPO.load(path, device="cpu") if algorithm == "ppo" else GroupActor.load(path)
            checkpoint_count += 1
            tensors = parameters(policy)
            assert digest(tensors) == record["initial_actor_sha256" if stage == "before" else "final_actor_sha256"]
            assert np.isfinite(tensors).all()
            if stage == "before":
                initial_parameters = tensors
            else:
                assert initial_parameters is not None
                np.testing.assert_allclose(np.linalg.norm(tensors-initial_parameters), record["actor_parameter_delta_l2"], rtol=1e-6)
            repeated = evaluate_policy(policy, environment, TEST_SEEDS)
            stored = [row for row in evaluations if row["environment"] == environment and row["algorithm"] == algorithm
                      and int(row["training_seed"]) == seed and row["stage"] == stage]
            assert len(stored) == len(TEST_SEEDS)
            for measured, saved in zip(repeated, stored):
                assert measured["evaluation_seed"] == int(saved["evaluation_seed"])
                assert measured["return"] == float(saved["return"])
                assert measured["length"] == int(saved["length"])
                if measured["final_distance"] is not None:
                    assert measured["final_distance"] == float(saved["final_distance"])
            np.testing.assert_allclose(np.mean([item["return"] for item in repeated]), record[f"{stage}_mean"], atol=1e-12)
        if algorithm == "ppo":
            initial = PPO.load(target / "ppo_initial.zip", device="cpu")
            final = PPO.load(target / "ppo_final.zip", device="cpu")
            assert not torch.equal(initial.policy.value_net.weight, final.policy.value_net.weight)
            paired = next(item for item in summary["runs"] if item["environment"] == environment
                          and item["training_seed"] == seed and item["algorithm"] == "grouped")
            assert paired["initial_actor_sha256"] == record["initial_actor_sha256"]
        else:
            episodes = load_csv(target / "grouped_episodes.csv")
            grouped_episode_count += len(episodes)
            assert len(episodes) % 4 == 0
            for index in range(0, len(episodes), 4):
                group = episodes[index:index+4]
                assert len({item["initial_state_sha256"] for item in group}) == 1
                assert len({item["context_seed"] for item in group}) == 1
                assert int(group[0]["context_seed"]) not in TEST_SEEDS+DEVELOPMENT_SEEDS
                np.testing.assert_allclose([float(item["advantage"]) for item in group],
                                           advantages(np.array([float(item["return"]) for item in group]), "standardized"), atol=1e-12)
            updates = load_csv(target / "grouped_updates.csv")
            assert updates and any(float(item["actor_parameter_delta"]) > 0 for item in updates)
            assert int(updates[-1]["environment_steps"]) == summary["training_steps_per_run"]
            used = sum(int(item["steps"]) for item in episodes)
            dropped = int(updates[-1]["discarded_incomplete_group_steps"])
            assert used+dropped == summary["training_steps_per_run"]
            assert not any("value" in key for key in GroupActor.load(target / "grouped_final.pt").state_dict())
    media_checks = {}
    for environment, slug in SLUGS.items():
        with Image.open(directory / slug / "before_after.gif") as gif:
            assert gif.n_frames > 20
            frames = []
            for index in (0, gif.n_frames//2, gif.n_frames-1):
                gif.seek(index)
                frames.append(np.asarray(gif.convert("RGB")).copy())
            changed = []
            for left, top, right, bottom in ((0, 68, 400, 368), (400, 68, 800, 368),
                                             (0, 444, 400, 744), (400, 444, 800, 744)):
                initial_pixels = frames[0][top:bottom, left:right].astype(float)
                assert initial_pixels.std() > 5
                motion = max(int(np.count_nonzero(np.any(np.abs(frame[top:bottom, left:right].astype(float)-initial_pixels) > 15, axis=-1))) for frame in frames[1:])
                assert motion > 30
                changed.append(motion)
            with imageio.get_reader(directory / slug / "before_after.mp4") as movie:
                assert movie.get_data(0).shape == movie.get_data(gif.n_frames-1).shape == (792, 800, 3)
            media_checks[environment] = {"frames": gif.n_frames, "changed_simulator_pixels": changed, "mp4_decoded": True}
    result: Dict[str, Any] = {"trained_runs": len(summary["runs"]), "checkpoints_reloaded": checkpoint_count,
                              "held_out_episode_evaluations_replayed": len(evaluations),
                              "every_recorded_test_return_exactly_reproduced": True,
                              "all_actors_changed_and_ppo_critics_changed": True,
                              "paired_initial_actor_weights_identical": True,
                              "same_state_grouped_training_episodes": grouped_episode_count,
                              "exact_environment_budgets_including_discarded_groups": True,
                              "media": media_checks}
    if reproduce:
        with TemporaryDirectory(prefix="mrp-real-mujoco-reproduction-") as temporary:
            repeated = Path(temporary)
            subprocess.run([sys.executable, "-m", "experiments.train_mujoco", "--output", str(repeated),
                            "--steps", str(summary["training_steps_per_run"]), "--seeds", str(len(summary["training_seeds"])),
                            "--seed", str(summary["training_seeds"][0])], cwd=ROOT, check=True)
            for name in ("evaluations.csv", "learning_curves.csv", "report.md", "slide_metrics.tex"):
                assert (directory / name).read_bytes() == (repeated / name).read_bytes(), f"Changed output: {name}"
            for environment, slug in SLUGS.items():
                for seed in summary["training_seeds"]:
                    for algorithm in ("ppo", "grouped"):
                        target = Path(slug) / f"seed_{seed}"
                        original = PPO.load(directory / target / "ppo_final.zip", device="cpu") if algorithm == "ppo" else GroupActor.load(directory / target / "grouped_final.pt")
                        restored = PPO.load(repeated / target / "ppo_final.zip", device="cpu") if algorithm == "ppo" else GroupActor.load(repeated / target / "grouped_final.pt")
                        np.testing.assert_array_equal(parameters(original), parameters(restored))
            result["full_training_reproduction"] = {"all_final_actor_tensors_exactly_identical": True,
                                                     "evaluations_curves_report_macros_byte_identical": True}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    output = ROOT / "results/mujoco_training"
    result = validate(output, args.reproduce)
    (output / "validation.json").write_text(json.dumps(result, indent=2)+"\n", encoding="ascii")
    if args.reproduce:
        (output / "reproduction.json").write_text(json.dumps(result, indent=2)+"\n", encoding="ascii")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()