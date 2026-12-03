"""Run actual PPO and grouped-outcome learning on two small MuJoCo tasks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
import torch

from src.mujoco_training import ENVIRONMENTS, GroupActor, evaluate_policy, make_environment, make_ppo, train_group_actor

ROOT = Path(__file__).resolve().parents[1]
SLUGS = {"InvertedPendulum-v5": "inverted_pendulum", "Reacher-v5": "reacher"}
COLORS = {"ppo": "#355C7D", "grouped": "#147D73"}
LABELS = {"ppo": "PPO (SB3, learned critic)", "grouped": "GRPO-style (grouped outcomes, no critic)"}
DEVELOPMENT_SEEDS = list(range(80000, 80005))
TEST_SEEDS = list(range(90000, 90020))


def write_csv(path: Path, records: List[Dict[str, Any]]) -> None:
    """Preserve every evaluation and optimizer diagnostic with stable column names."""
    if not records:
        return
    with path.open("w", encoding="ascii", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def parameters(policy: Any) -> np.ndarray:
    """Extract actor-only parameters for proof of learning and initialization checks."""
    if isinstance(policy, PPO):
        modules = [policy.policy.mlp_extractor.policy_net, policy.policy.action_net]
        tensors = [parameter.detach().flatten() for module in modules for parameter in module.parameters()]
        tensors.append(policy.policy.log_std.detach().flatten())
    else:
        tensors = [parameter.detach().flatten() for parameter in policy.network.parameters()]
        tensors.extend(parameter.detach().flatten() for parameter in policy.action_net.parameters())
        tensors.append(policy.log_std.detach().flatten())
    return torch.cat(tensors).cpu().numpy().copy()


def digest(values: np.ndarray) -> str:
    """Hash learned actor values rather than archive timestamps."""
    return hashlib.sha256(values.tobytes()).hexdigest()


class EvaluationCallback(BaseCallback):
    """Evaluate only between PPO rollout batches, without changing its training RNG."""

    def __init__(self, environment: str, record: Any, interval: int) -> None:
        super().__init__(verbose=0)
        self.environment = environment
        self.record = record
        self.interval = interval
        self.next_evaluation = interval

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        if self.num_timesteps >= self.next_evaluation:
            self.record(self.num_timesteps, self.model)
            self.next_evaluation += self.interval


def record_movie(policy: Any, environment: str, seed: int) -> Dict[str, Any]:
    """Render a deterministic learned policy from a declared held-out initial state."""
    env = make_environment(environment, render=True)
    frames, accumulated = [], [0.]
    try:
        observation, _ = env.reset(seed=seed)
        frames.append(Image.fromarray(env.render()))
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = policy.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            accumulated.append(accumulated[-1]+float(reward))
            frames.append(Image.fromarray(env.render()))
        return {"frames": frames, "accumulated": accumulated,
                "dt": float(env.unwrapped.dt), "terminated": bool(terminated)}
    finally:
        env.close()


def render_comparison(output: Path, environment: str, policies: List[Any]) -> None:
    """Four real simulator panels: initial and final policies for each algorithm."""
    from matplotlib.font_manager import findfont

    font = ImageFont.truetype(findfont("DejaVu Sans"), size=16)
    movies = [record_movie(policy, environment, TEST_SEEDS[0]) for policy in policies]
    count = max(len(movie["frames"]) for movie in movies)
    frames = []
    labels = ["PPO | before training", "PPO | trained final policy",
              "GRPO-style | before training", "GRPO-style | trained final policy"]
    frame_indices = list(range(0, count, 2))
    if frame_indices[-1] != count-1:
        frame_indices.append(count-1)
    for frame_index in frame_indices:
        canvas = Image.new("RGB", (800, 792), "#F5F7F7")
        drawing = ImageDraw.Draw(canvas)
        drawing.text((12, 8), f"{environment} | actual learned policies | held-out reset seed {TEST_SEEDS[0]}", font=font, fill="#223038")
        for panel, movie in enumerate(movies):
            left, top = (panel % 2)*400, 40+(panel // 2)*376
            index = min(frame_index, len(movie["frames"])-1)
            canvas.paste(movie["frames"][index], (left, top+28))
            drawing.text((left+10, top+3), labels[panel], font=font, fill="#223038")
            finished = frame_index >= len(movie["frames"])-1
            state = ("TERMINATED" if movie["terminated"] else "TIME LIMIT") if finished else "RUNNING"
            drawing.text((left+10, top+335), f"{state} | t={index*movie['dt']:.2f}s | R={movie['accumulated'][index]:.2f}", font=font, fill="#223038")
        frames.append(canvas)
    duration = movies[0]["dt"]*2/(.5 if environment == "Reacher-v5" else 1.)
    frames[0].save(output / "before_after.gif", save_all=True, append_images=frames[1:], duration=round(duration*1000), loop=0)
    with imageio.get_writer(output / "before_after.mp4", fps=1/duration, codec="libx264", macro_block_size=2) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    frames[-1].save(output / "before_after.png")


def plots(output: Path, curves: List[Dict[str, Any]], final_records: List[Dict[str, Any]]) -> None:
    """Show actual checkpoint budgets; aggregate across independent training seeds."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for axis, environment in zip(axes, ENVIRONMENTS):
        for algorithm in ("ppo", "grouped"):
            seeds = sorted({row["training_seed"] for row in curves if row["environment"] == environment and row["algorithm"] == algorithm})
            progress = []
            for seed in seeds:
                rows = sorted([row for row in curves if row["environment"] == environment and row["algorithm"] == algorithm
                               and row["training_seed"] == seed], key=lambda row: row["environment_steps"])
                progress.append(rows)
                axis.plot([row["environment_steps"] for row in rows], [row["mean_return"] for row in rows], color=COLORS[algorithm], alpha=.22, linewidth=.8)
            checkpoints = sorted(set.intersection(*[{row["evaluation_index"] for row in rows} for rows in progress]))
            means, deviations, locations = [], [], []
            for checkpoint in checkpoints:
                selected = [next(row for row in rows if row["evaluation_index"] == checkpoint) for rows in progress]
                values = np.array([row["mean_return"] for row in selected])
                means.append(values.mean())
                deviations.append(values.std(ddof=1) if len(values) > 1 else 0.)
                locations.append(np.mean([row["environment_steps"] for row in selected]))
            means, deviations = np.asarray(means), np.asarray(deviations)
            axis.plot(locations, means, label=LABELS[algorithm], color=COLORS[algorithm], linewidth=2)
            axis.fill_between(locations, means-deviations, means+deviations, color=COLORS[algorithm], alpha=.1)
        axis.set(title=environment, xlabel="Training environment transitions", ylabel="Development mean episode return")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(fontsize=8, loc="best")
    figure.savefig(output / "learning_curves.png", dpi=180)
    figure.savefig(output / "learning_curves.pdf")
    plt.close(figure)


def dashboard(output: Path, summaries: List[Dict[str, Any]]) -> None:
    """Provide an immediately usable local viewer for trained-policy evidence."""
    rows = "".join(f"<tr><td>{item['environment']}</td><td>{LABELS[item['algorithm']]}</td><td>{item['before_mean']:.2f}</td><td>{item['after_mean']:.2f}</td><td>{item['after_seed_sd']:.2f}</td></tr>" for item in summaries)
    sections = "".join(f'<section><h2>{environment}</h2><img src="{slug}/before_after.gif" alt="Initial versus actually trained MuJoCo policies"><p>First declared training seed. Evaluation reset seed 90000. Final checkpoint, not best checkpoint. Terminated panels hold their last frame.</p><a href="{slug}/before_after.mp4">MP4 video</a></section>' for environment, slug in SLUGS.items())
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MuJoCo Training Results</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f5f7f7;color:#223038;font:16px Georgia,serif;line-height:1.55}}header,section{{max-width:1080px;padding:24px 20px;margin:auto}}h1{{font-size:30px}}h2{{font-size:24px}}img{{display:block;width:100%;height:auto}}section img{{max-width:800px}}a{{color:#147d73}}.table{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font:14px monospace}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #ccd5d3}}header{{border-bottom:2px solid #147d73}}</style>
<header><h1>MuJoCo Training Results</h1><p>Real neural policy learning on InvertedPendulum and Reacher. PPO with a learned critic versus a continuous-control GRPO-style adaptation without a critic. Native rewards; held-out evaluation states.</p><img src="learning_curves.png" alt="Learning curves across training seeds"><p>Curves: development evaluation means; bands: training-seed standard deviation. Actual checkpoint budgets can differ slightly across grouped runs.</p><div class="table"><table><tr><th>Environment</th><th>Method</th><th>Before</th><th>After</th><th>After seed SD</th></tr>{rows}</table></div><p><a href="report.md">Experiment report</a> | <a href="evaluations.csv">All held-out evaluations</a> | <a href="summary.json">Protocol and checkpoints</a></p></header>{sections}</html>\n'''
    (output / "index.html").write_text(page, encoding="ascii")


def run(output: Path, steps: int, seeds: int, seed: int, evaluation_interval: int = 8192) -> None:
    """Train both algorithms from identical initial actor weights for every seed."""
    if steps < 512 or steps % 512 or seeds < 1:
        raise ValueError("steps must be a positive multiple of 512, >=512; seeds >=1")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    curves, evaluations, run_records = [], [], []
    for environment in ENVIRONMENTS:
        environment_directory = output / SLUGS[environment]
        environment_directory.mkdir(exist_ok=True)
        for training_seed in range(seed, seed+seeds):
            directory = environment_directory / f"seed_{training_seed}"
            directory.mkdir(exist_ok=True)
            env = make_environment(environment)
            try:
                model = make_ppo(env, training_seed)
                actor = GroupActor.from_ppo(model)
                initial = parameters(model)
                np.testing.assert_array_equal(initial, parameters(actor))
                model.save(directory / "ppo_initial.zip")
                actor.save(directory / "grouped_initial.pt", {"environment": environment, "seed": training_seed})
                model.set_logger(configure(str(directory / "ppo_logs"), ["csv"]))
                for algorithm, policy in (("ppo", model), ("grouped", actor)):
                    run_started = perf_counter()
                    torch.manual_seed(training_seed)
                    policy_initial = parameters(policy)
                    checkpoint_index = [0]
                    def record(count: int, current: Any) -> None:
                        observations = evaluate_policy(current, environment, DEVELOPMENT_SEEDS)
                        curves.append({"environment": environment, "algorithm": algorithm,
                                       "training_seed": training_seed, "evaluation_index": checkpoint_index[0],
                                       "environment_steps": count,
                                       "mean_return": float(np.mean([item["return"] for item in observations])),
                                       "mean_episode_length": float(np.mean([item["length"] for item in observations]))})
                        checkpoint_index[0] += 1
                    record(0, policy)
                    before = evaluate_policy(policy, environment, TEST_SEEDS)
                    for observation in before:
                        evaluations.append({"environment": environment, "algorithm": algorithm,
                                            "training_seed": training_seed, "stage": "before", **observation})
                    if algorithm == "ppo":
                        policy.learn(total_timesteps=steps, callback=EvaluationCallback(environment, record, evaluation_interval))
                        actual_steps = int(policy.num_timesteps)
                        policy.save(directory / "ppo_final.zip")
                    else:
                        next_evaluation = [evaluation_interval]
                        def grouped_progress(count: int, current: Any) -> None:
                            if count >= next_evaluation[0] and count < steps:
                                record(count, current)
                                next_evaluation[0] += evaluation_interval
                        updates, episodes, optimizer = train_group_actor(env, actor, steps, training_seed, grouped_progress)
                        actual_steps = steps
                        actor.save(directory / "grouped_final.pt", {"environment": environment, "seed": training_seed, "steps": steps}, optimizer)
                        write_csv(directory / "grouped_updates.csv", updates)
                        write_csv(directory / "grouped_episodes.csv", episodes)
                    record(actual_steps, policy)
                    after = evaluate_policy(policy, environment, TEST_SEEDS)
                    for observation in after:
                        evaluations.append({"environment": environment, "algorithm": algorithm,
                                            "training_seed": training_seed, "stage": "after", **observation})
                    final = parameters(policy)
                    assert not np.array_equal(policy_initial, final), "Actor did not learn"
                    delta = float(np.linalg.norm(final-policy_initial))
                    record_item = {"environment": environment, "algorithm": algorithm, "training_seed": training_seed,
                                   "training_environment_steps": actual_steps, "initial_actor_sha256": digest(policy_initial),
                                   "final_actor_sha256": digest(final), "actor_parameter_delta_l2": delta,
                                   "before_mean": float(np.mean([item["return"] for item in before])),
                                   "after_mean": float(np.mean([item["return"] for item in after])),
                                   "wall_seconds": perf_counter()-run_started}
                    run_records.append(record_item)
                    print(environment, algorithm, "seed", training_seed, "before", round(record_item["before_mean"], 3),
                          "after", round(record_item["after_mean"], 3), "seconds", round(record_item["wall_seconds"], 1), flush=True)
                    write_csv(output / "evaluations.csv", evaluations)
                    write_csv(output / "learning_curves.csv", curves)
                    (output / "runs.json").write_text(json.dumps(run_records, indent=2)+"\n", encoding="ascii")
            finally:
                env.close()
        initial_ppo = PPO.load(environment_directory / f"seed_{seed}" / "ppo_initial.zip", device="cpu")
        final_ppo = PPO.load(environment_directory / f"seed_{seed}" / "ppo_final.zip", device="cpu")
        initial_grouped = GroupActor.load(environment_directory / f"seed_{seed}" / "grouped_initial.pt")
        final_grouped = GroupActor.load(environment_directory / f"seed_{seed}" / "grouped_final.pt")
        render_comparison(environment_directory, environment, [initial_ppo, final_ppo, initial_grouped, final_grouped])
    summaries = []
    for environment in ENVIRONMENTS:
        for algorithm in ("ppo", "grouped"):
            selected = [item for item in run_records if item["environment"] == environment and item["algorithm"] == algorithm]
            values = np.array([item["after_mean"] for item in selected])
            summaries.append({"environment": environment, "algorithm": algorithm,
                              "before_mean": float(np.mean([item["before_mean"] for item in selected])),
                              "after_mean": float(values.mean()), "after_seed_sd": float(values.std(ddof=1)) if seeds > 1 else 0.,
                              "per_training_seed_final_means": values.tolist()})
    metadata = {"training_seeds": list(range(seed, seed+seeds)), "training_steps_per_run": steps,
                "development_seeds": DEVELOPMENT_SEEDS, "held_out_test_seeds": TEST_SEEDS,
                "torch": torch.__version__, "sb3": stable_baselines3.__version__, "mujoco": mujoco.__version__,
                "device": "cpu", "torch_threads": 1, "native_rewards": True,
                "pendulum_episode_cap": 200, "reacher_episode_cap": 50,
                "grouped_beta": 0., "grouped_group_size": 4, "grouped_contexts_per_update": 4,
                "actor_hidden_sizes": [64, 64], "summaries": summaries,
                "runs": run_records, "wall_seconds": perf_counter()-started}
    (output / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="ascii")
    macros = {"MuJoCoBudget": str(steps), "MuJoCoSeeds": str(seeds),
              "PendulumPPO": f"{summaries[0]['after_mean']:.1f}",
              "PendulumGrouped": f"{summaries[1]['after_mean']:.1f}",
              "ReacherPPO": f"{summaries[2]['after_mean']:.2f}",
              "ReacherGrouped": f"{summaries[3]['after_mean']:.2f}"}
    (output / "slide_metrics.tex").write_text("".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()), encoding="ascii")
    plots(output, curves, evaluations)
    dashboard(output, summaries)
    report = ["# Actual MuJoCo Training Results", "", f"{seeds} training seeds per algorithm/environment; {steps} actual environment transitions per run.",
              "", "No hand-coded feedback or inverse kinematics initializes the trained policies. Both start with identical random neural actors.",
              "PPO is Stable-Baselines3 with a learned critic and GAE; grouped is a critic-free continuous-control GRPO-style adaptation.",
              "Native rewards; Pendulum is explicitly capped at 200 steps, Reacher at its native 50 steps.",
              "", "| Environment | Method | Initial held-out return | Final held-out return | SD across training seeds |",
              "| --- | --- | ---: | ---: | ---: |"]
    for item in summaries:
        report.append(f"| {item['environment']} | {LABELS[item['algorithm']]} | {item['before_mean']:.3f} | {item['after_mean']:.3f} | {item['after_seed_sd']:.3f} |")
    report += ["", "## Evaluation and limitations", "",
               "Twenty held-out initial-state/target seeds are evaluated deterministically for every trained model, before and after training.",
               "The learning curve uses five separate development reset seeds. No best-checkpoint or best-training-seed selection is used.",
               "Thin curves are individual training seeds; shaded bands are +/- one training-seed SD, not confidence intervals.",
               "Grouped evaluations occur after complete update batches, so their actual checkpoint transition counts differ slightly; thick curve x values are mean actual budgets for the corresponding evaluation ordinal, not interpolated runs.",
               "GRPO-style gives one standardized native episode-return weight to every action and averages within each trajectory before across trajectories. This length-weighted surrogate is not raw-return REINFORCE.",
               "It uses same-full-initial-state groups with independent Gaussian action sampling, clipped ratios, beta=0 (no reference KL), and no critic. It is not original token-level GRPO.",
               "PPO and grouped policies share initial actors, architectures, native action bounds, and interaction budgets, but not identical optimizer work, objectives, or hyperparameters.",
               "The policy samples Gaussian latent actions; only executed actions are clipped. Likelihoods use stored pre-clipping actions, matching SB3 semantics.",
               "Incomplete final groups count against the budget but are not used as complete-return training examples. Their counts are in grouped_updates.csv.",
               "Models are final checkpoints. Before/after media use the first declared training seed and held-out reset seed 90000. Failed episodes hold their final frame, not additional simulated steps.",
               "Three training seeds are a small educational comparison, not a statistically decisive benchmark or universal method ranking.",
               "", "## Files", "", "[Local trained-policy viewer](index.html), [learning curves](learning_curves.png), [all evaluations](evaluations.csv), [summary and versions](summary.json).", ""]
    (output / "report.md").write_text("\n".join(report), encoding="ascii")
    print("Total seconds:", round(perf_counter()-started, 1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2201)
    parser.add_argument("--output", type=Path, default=ROOT / "results/mujoco_training")
    args = parser.parse_args()
    run(args.output, args.steps, args.seeds, args.seed)


if __name__ == "__main__":
    main()