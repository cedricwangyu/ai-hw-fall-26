"""Train categorical policies across seeds with matched reward-sample budgets."""

import argparse
import csv
from dataclasses import fields
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.bandit import CategoricalBandit, probabilities
from src.training import train_clipped, train_estimators

ROOT = Path(__file__).resolve().parents[1]
ESTIMATORS = ("reinforce", "centered", "loo", "standardized", "centered_compensated")
ALGORITHMS = ESTIMATORS+("ppo", "grpo")
SCENARIOS = {"multilevel": ([0., 1., 4.], 0.), "noisy": ([0., 1., 4.], .7), "binary": ([0., 0., 1.], 0.)}
LABELS = {"reinforce": "REINFORCE", "centered": "Centered", "loo": "LOO",
          "standardized": "Standardized", "centered_compensated": "Centered (LR compensated)",
          "ppo": "PPO-style + fitted value", "grpo": "GRPO-style (no critic)"}
COLORS = {"reinforce": "#355C7D", "centered": "#B54538", "loo": "#147D73",
          "standardized": "#8D6399", "centered_compensated": "#8A781C", "ppo": "#355C7D", "grpo": "#B54538"}


def mean_se(values: np.ndarray) -> tuple:
    """Mean and sample standard error across independent seeds, not timesteps."""
    return values.mean(axis=0), values.std(axis=0, ddof=1)/np.sqrt(values.shape[0])


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write stable, English-labelled machine-readable records."""
    with path.open("w", encoding="ascii", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(figure: Any, directory: Path, name: str) -> None:
    """Export both PDF for Beamer and PNG for direct inspection."""
    figure.savefig(directory / f"{name}.pdf")
    figure.savefig(directory / f"{name}.png", dpi=180)
    plt.close(figure)


def make_plots(archive: Dict[str, np.ndarray], summaries: List[Dict[str, Any]], output: Path, batch_size: int, updates: int) -> None:
    """Keep unclipped estimators and multi-epoch clipped trainers in separate rows."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    samples = np.arange(updates+1)*batch_size
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for column, scenario in enumerate(SCENARIOS):
        for row, methods in enumerate((ESTIMATORS, ("ppo", "grpo"))):
            axis = axes[row, column]
            for algorithm in methods:
                values = archive[f"{scenario}_g4_lr0.1__{algorithm}__expected_rewards"]
                mean, se = mean_se(values)
                axis.plot(samples, mean, label=LABELS[algorithm], color=COLORS[algorithm],
                          linestyle="--" if algorithm == "centered_compensated" else "-", linewidth=1.6)
                axis.fill_between(samples, mean-1.96*se, mean+1.96*se, color=COLORS[algorithm], alpha=.10)
            axis.axhline(max(SCENARIOS[scenario][0]), color="#555555", linestyle=":", linewidth=.8)
            axis.set(title=f"{scenario.capitalize()} | {'1-step estimators' if row == 0 else '4-epoch clipped training'}",
                     xlabel="Reward samples", ylabel="Exact expected reward")
            axis.spines[["top", "right"]].set_visible(False)
            if column == 0:
                axis.legend(fontsize=7, loc="lower right")
    save_figure(figure, output, "learning_curves")
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for algorithm in ESTIMATORS:
        for axis, key, xlabel, values in ((axes[0], "group_size", "Group size (LR=0.1)", [2, 4, 8]),
                                          (axes[1], "learning_rate", "Base learning rate (G=4)", [.05, .1, .2])):
            selected = [next(item for item in summaries if item["scenario"] == "multilevel" and item["algorithm"] == algorithm
                             and item[key] == value and item["group_size"] == (value if key == "group_size" else 4)
                             and item["learning_rate"] == (.1 if key == "group_size" else value)) for value in values]
            axis.errorbar(values, [item["final_reward_mean"] for item in selected],
                          yerr=[1.96*item["final_reward_se"] for item in selected],
                          label=LABELS[algorithm], color=COLORS[algorithm], marker="o",
                          linestyle="--" if algorithm == "centered_compensated" else "-")
            axis.set(xlabel=xlabel, ylabel="Final expected reward", xticks=values)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7)
    save_figure(figure, output, "sensitivity")
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.3), constrained_layout=True)
    for algorithm in ("ppo", "grpo"):
        prefix = f"multilevel_g4_lr0.1__{algorithm}__"
        for axis, field, title, offset in ((axes[0], "reference_kls", "Exact KL to fixed reference", 0),
                                           (axes[1], "clip_fractions", "Reward-surrogate clipped fraction", 1)):
            mean, se = mean_se(archive[prefix+field])
            axis.plot(samples[offset:], mean, label=LABELS[algorithm], color=COLORS[algorithm])
            axis.fill_between(samples[offset:], mean-1.96*se, mean+1.96*se, color=COLORS[algorithm], alpha=.12)
            axis.set(title=title, xlabel="Reward samples")
    value_mean, value_se = mean_se(archive["multilevel_g4_lr0.1__ppo__value_predictions"])
    reward_mean, _ = mean_se(archive["multilevel_g4_lr0.1__ppo__expected_rewards"])
    axes[2].plot(samples, value_mean, label="Fitted scalar value", color="#147D73")
    axes[2].fill_between(samples, value_mean-1.96*value_se, value_mean+1.96*value_se, color="#147D73", alpha=.15)
    axes[2].plot(samples, reward_mean, label="Exact actor value (evaluation)", color="#223038", linestyle="--")
    axes[2].set(title="PPO-style critic actually learns", xlabel="Reward samples")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(fontsize=7)
    save_figure(figure, output, "training_diagnostics")
    figure, axis = plt.subplots(figsize=(7.8, 3.8), constrained_layout=True)
    for algorithm in ("loo", "centered", "centered_compensated", "ppo", "grpo"):
        mean, se = mean_se(archive[f"multilevel_g4_lr0.1__{algorithm}__expected_rewards"])
        axis.plot(samples, mean, label=LABELS[algorithm], color=COLORS[algorithm],
                  linestyle="--" if algorithm == "centered_compensated" else "-")
        axis.fill_between(samples, mean-1.96*se, mean+1.96*se, color=COLORS[algorithm], alpha=.1)
    axis.set(xlabel="Reward samples", ylabel="Exact expected reward", title="Actual policy training | multilevel bandit, G=4")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize=8, loc="lower right")
    save_figure(figure, output, "training_slide")


def run(output: Path, seeds: int = 20, updates: int = 160, seed: int = 2201) -> None:
    """Run the declared grid without selecting seeds or tuning from final results."""
    if seeds < 2 or updates < 1:
        raise ValueError("require at least two seeds and one update")
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    batch_size = 64
    configs = [(scenario, group_size, .1) for scenario in SCENARIOS for group_size in (2, 4, 8)]
    configs += [("multilevel", 4, rate) for rate in (.05, .2)]
    archive: Dict[str, np.ndarray] = {}
    summaries, run_rows, curve_rows = [], [], []
    max_identity_error = 0.0
    for scenario, group_size, learning_rate in configs:
        rewards, noise = SCENARIOS[scenario]
        bandit = CategoricalBandit(np.array(rewards), noise)
        config_id = f"{scenario}_g{group_size}_lr{learning_rate:g}"
        initial = np.zeros(3)
        initial_reward = bandit.expected_reward(initial)
        threshold = initial_reward+.9*(max(rewards)-initial_reward)
        for algorithm in ALGORITHMS:
            rate = learning_rate*(group_size/(group_size-1) if algorithm == "centered_compensated" else 1.)
            method = "centered" if algorithm == "centered_compensated" else algorithm
            trajectories = []
            for seed_index in range(seeds):
                function = train_estimators if algorithm in ESTIMATORS else train_clipped
                trajectory = function(bandit, initial, method, updates=updates, batch_size=batch_size,
                                      group_size=group_size, learning_rate=rate, seed=seed+seed_index)
                trajectories.append(trajectory)
                reached = np.flatnonzero(trajectory.expected_rewards >= threshold)
                run_rows.append({"configuration": config_id, "scenario": scenario, "group_size": group_size,
                                 "learning_rate": learning_rate, "effective_learning_rate": rate,
                                 "algorithm": algorithm, "seed": seed+seed_index, "reward_samples": updates*batch_size,
                                 "actor_steps": updates*(1 if algorithm in ESTIMATORS else 4),
                                 "final_reward": float(trajectory.expected_rewards[-1]),
                                 "final_optimal_probability": float(trajectory.optimal_probabilities[-1]),
                                 "mean_curve_reward": float(np.trapz(trajectory.expected_rewards, dx=1)/updates),
                                 "first_samples_to_90pct_gap": int(reached[0]*batch_size) if reached.size else "not_reached",
                                 "final_probabilities": json.dumps(probabilities(trajectory.logits[-1]).tolist())})
            prefix = f"{config_id}__{algorithm}__"
            for field in fields(trajectories[0]):
                archive[prefix+field.name] = np.stack([getattr(trajectory, field.name) for trajectory in trajectories])
            values = archive[prefix+"expected_rewards"]
            mean, se = mean_se(values)
            final_mean, final_se = float(mean[-1]), float(se[-1])
            auc = np.trapz(values, dx=1, axis=1)/updates
            auc_mean, auc_se = mean_se(auc)
            summaries.append({"configuration": config_id, "scenario": scenario, "group_size": group_size,
                              "learning_rate": learning_rate, "effective_learning_rate": rate,
                              "algorithm": algorithm, "final_reward_mean": final_mean, "final_reward_se": final_se,
                              "mean_curve_reward": float(auc_mean), "mean_curve_reward_se": float(auc_se)})
            for update in range(updates+1):
                curve_rows.append({"configuration": config_id, "algorithm": algorithm, "update": update,
                                   "reward_samples": update*batch_size, "mean_expected_reward": float(mean[update]),
                                   "seed_standard_error": float(se[update]),
                                   "pointwise_95pct_low": float(mean[update]-1.96*se[update]),
                                   "pointwise_95pct_high": float(mean[update]+1.96*se[update])})
        compensated = archive[f"{config_id}__centered_compensated__logits"]
        loo = archive[f"{config_id}__loo__logits"]
        error = float(np.max(np.abs(compensated-loo)))
        np.testing.assert_allclose(compensated, loo, atol=1e-11, rtol=1e-11)
        max_identity_error = max(max_identity_error, error)
        print(config_id, "completed", flush=True)
    np.savez_compressed(output / "trajectories.npz", **archive)
    write_csv(output / "runs.csv", run_rows)
    write_csv(output / "curves.csv", curve_rows)
    write_csv(output / "final_metrics.csv", summaries)
    metadata = {"experiment": "Actual categorical policy training; not full PPO/GRPO replication.",
                "numpy": np.__version__, "seeds": list(range(seed, seed+seeds)), "updates": updates,
                "batch_size": batch_size, "reward_samples_per_run": batch_size*updates,
                "initial_logits": [0., 0., 0.], "initial_probabilities": [1/3]*3,
                "actor_optimizer": "plain gradient ascent; no momentum or gradient clipping",
                "clipped_epochs": 4, "clip_epsilon": .2, "beta_both_clipped_trainers": .02,
                "critic_mse_learning_rate": .1, "initial_critic": 0.,
                "max_centered_compensated_loo_logit_error": max_identity_error,
                "total_runs": len(run_rows), "summaries": summaries}
    (output / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False)+"\n", encoding="ascii")
    main_results = {item["algorithm"]: item for item in summaries if item["scenario"] == "multilevel"
                    and item["group_size"] == 4 and item["learning_rate"] == .1}
    macros = {"TrainingSeeds": str(seeds), "TrainingRuns": str(len(run_rows)),
              "TrainingBudget": str(batch_size*updates),
              "TrainingPPOFinal": f"{main_results['ppo']['final_reward_mean']:.4f}",
              "TrainingGRPOFinal": f"{main_results['grpo']['final_reward_mean']:.4f}"}
    (output / "slide_metrics.tex").write_text("".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in macros.items()), encoding="ascii")
    make_plots(archive, summaries, output, batch_size, updates)
    report = ["# Actual Policy Training Results", "", f"{len(run_rows)} completed runs; {seeds} seeds per setting; {updates*batch_size} reward samples per run.",
              "", "All policies start uniform. Exact expected reward is evaluated without extra samples or oracle-gradient updates.",
              "Intervals in plots are pointwise normal mean +/- 1.96 seed SE, not simultaneous confidence bands.",
              "", "## Main results (G=4, base learning rate 0.1)", "",
              "| Scenario | Method | Initial reward | Final reward (mean +/- SE) | Mean curve reward |",
              "| --- | --- | ---: | ---: | ---: |"]
    for item in summaries:
        if item["group_size"] == 4 and item["learning_rate"] == .1:
            initial_mean = np.mean(SCENARIOS[item["scenario"]][0])
            report.append(f"| {item['scenario']} | {LABELS[item['algorithm']]} | {initial_mean:.4f} | {item['final_reward_mean']:.4f} +/- {item['final_reward_se']:.4f} | {item['mean_curve_reward']:.4f} |")
    report += ["", "## Interpretation and boundaries", "",
               f"Compensated centered and LOO training agree to maximum logit error {max_identity_error:.3g} across the grid.",
               "This is a pathwise consequence of the estimator identity with plain gradient ascent and paired RNG streams, not a new convergence theorem.",
               "The learning-rate sweep (0.05, 0.1, 0.2) and group-size sweep (2, 4, 8) are reported without selecting a winner.",
               "Unclipped estimators use one actor step per batch and no KL penalty. The clipped suite uses four actor steps and beta=0.02 for both trainers.",
               "Compare within suites: equal reward budgets do not imply equal optimizer work or identical objectives.",
               "PPO-style fits a scalar one-state critic; no temporal GAE is needed for terminal one-step episodes. GRPO-style has no critic.",
               "The exact categorical KL replaces the original sampled proxy. No LLM, MuJoCo learning, universal ranking, or convergence claim is made.",
               "The displayed mean curve reward is trapezoidal area divided by the sample budget, not realized online return or cumulative regret.",
               "Steps-to-threshold is first crossing, not sustained success. Non-reached runs remain labelled not_reached.",
               "", "## Artifacts", "", "[Learning curves](learning_curves.png), [sensitivity](sensitivity.png), [critic/KL diagnostics](training_diagnostics.png).",
               "[Per-seed metrics](runs.csv), [curve means and SEs](curves.csv), [all final metrics](final_metrics.csv), [protocol metadata](summary.json).", ""]
    (output / "report.md").write_text("\n".join(report), encoding="ascii")
    (output / "runtime.json").write_text(json.dumps({"wall_seconds": perf_counter()-started}, indent=2)+"\n", encoding="ascii")
    print(f"Completed {len(run_rows)} training runs in {perf_counter()-started:.1f} seconds.")


def main() -> None:
    """Parse reproducible training configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/training")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--updates", type=int, default=160)
    parser.add_argument("--seed", type=int, default=2201)
    args = parser.parse_args()
    run(args.output, args.seeds, args.updates, args.seed)


if __name__ == "__main__":
    main()