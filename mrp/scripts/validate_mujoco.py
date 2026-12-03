"""Validate optional MuJoCo trajectory reproducibility and actual rendered motion."""

import json
from pathlib import Path
from typing import Any, Dict

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from src.mujoco_rollouts import collect_group
from src.policy_gradient import advantages

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Check saved trajectories against a fresh no-render rollout and decode media."""
    directory = ROOT / "results/mujoco"
    summary = json.loads((directory / "summary.json").read_text(encoding="ascii"))
    reports: Dict[str, Any] = {}
    for environment, metadata in summary["environments"].items():
        slug = "inverted_pendulum" if environment.startswith("Inverted") else "reacher"
        target = directory / slug
        repeated, _ = collect_group(environment, horizon=summary["requested_pendulum_horizon"], seed=summary["seed"])
        returns = []
        scores = []
        for index, rollout in enumerate(repeated):
            with np.load(target / f"trajectory_{index+1}.npz") as saved:
                for field in ("observations", "actions", "rewards", "times", "initial_state", "positions", "trajectory_score"):
                    np.testing.assert_array_equal(saved[field], getattr(rollout, field))
                np.testing.assert_array_equal(saved["initial_state"], repeated[0].initial_state)
            assert rollout.rewards.sum() == metadata["trajectories"][index]["return"]
            assert rollout.terminated == metadata["trajectories"][index]["terminated"]
            assert rollout.truncated == metadata["trajectories"][index]["truncated"]
            returns.append(rollout.rewards.sum())
            scores.append(rollout.trajectory_score)
        score_array = np.asarray(scores)
        centered = np.mean(advantages(np.asarray(returns), "centered")[:, None]*score_array, axis=0)
        loo = np.mean(advantages(np.asarray(returns), "loo")[:, None]*score_array, axis=0)
        np.testing.assert_allclose(centered, .75*loo, atol=1e-10)
        with Image.open(target / "rollouts.gif") as animation:
            frame_count = animation.n_frames
            assert frame_count > 10
            animation.seek(0)
            first = np.asarray(animation.convert("RGB")).copy()
            animation.seek(frame_count-1)
            last = np.asarray(animation.convert("RGB")).copy()
            crops = [(0, 108, 400, 408), (400, 108, 800, 408),
                     (0, 524, 400, 824), (400, 524, 800, 824)]
            motion_pixels = []
            for left, top, right, bottom in crops:
                initial_pixels = first[top:bottom, left:right].astype(float)
                final_pixels = last[top:bottom, left:right].astype(float)
                assert initial_pixels.std() > 5
                changed = int(np.count_nonzero(np.any(np.abs(final_pixels-initial_pixels) > 15, axis=-1)))
                assert changed > 30, f"No visible simulator motion: {environment}"
                motion_pixels.append(changed)
        with imageio.get_reader(target / "rollouts.mp4") as movie:
            first_video = movie.get_data(0)
            last_video = movie.get_data(frame_count-1)
            assert first_video.shape == last_video.shape == (910, 800, 3)
            assert np.any(first_video != last_video)
        reports[environment] = {"same_seed_all_trajectory_arrays_identical": True,
                                 "full_initial_states_identical": True, "gif_frames": frame_count,
                                 "changed_simulator_pixels_by_trajectory": motion_pixels,
                                 "mp4_decoded": True, "sample_centered_loo_identity": True}
    (directory / "validation.json").write_text(json.dumps(reports, indent=2)+"\n", encoding="ascii")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()