"""Reproduce CPU Monte Carlo checks, tables, and presentation-ready figures."""

import argparse
import csv
import json
import platform
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.bandit import CategoricalBandit, FloatArray, probabilities
from src.policy_gradient import METHODS, estimate, exact_moments, loo_covariance

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"reinforce": "#355C7D", "centered": "#BB4C39", "loo": "#188577", "standardized": "#8D6399"}
LABELS = {"reinforce": "REINFORCE", "centered": "Group mean", "loo": "Leave-one-out", "standardized": "Standardized"}


def cosine(left: FloatArray, right: FloatArray) -> float:
    """Return vector cosine, or NaN if either vector has zero norm."""
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator else float("nan")


def save_figure(figure: Any, directory: Path, name: str) -> None:
    """Save identical vector and raster outputs and release renderer resources."""
    figure.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def make_figures(rows: List[Dict[str, Any]], directory: Path) -> None:
    """Plot Monte Carlo means with pointwise intervals and clearly labeled risks."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})
    selected = [row for row in rows if row["scenario"] == "multilevel"]
    figure, axis = plt.subplots(figsize=(7.4, 3.8), constrained_layout=True)
    for method in METHODS[:3]:
        series = [row for row in selected if row["method"] == method]
        sizes = np.array([row["group_size"] for row in series])
        axis.errorbar(sizes, [row["projection_scale"] for row in series], yerr=[1.96*row["projection_se"] for row in series], marker="o", capsize=3, label=LABELS[method], color=COLORS[method], linestyle="none")
    sizes = np.arange(2, 65)
    axis.plot(sizes, 1-1/sizes, color=COLORS["centered"], lw=1.3, label="Theory: (G-1)/G")
    axis.axhline(1, color="#444444", lw=1, linestyle="--")
    axis.set(xscale="log", xlabel="Group size G", ylabel="Projection onto exact gradient / squared norm", title="Self-inclusion shrinks the mean; LOO corrects it")
    axis.legend(fontsize=9, ncol=2)
    save_figure(figure, directory, "baseline_scaling")

    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for method in METHODS[:3]:
        series = [row for row in selected if row["method"] == method]
        sizes = [row["group_size"] for row in series]
        for axis, key, title in zip(axes, ["bias_norm", "variance_trace", "mse"], ["Bias norm (MC estimate)", "Single-group variance", "Single-group MSE"]):
            axis.plot(sizes, [row[key] for row in series], "o-", color=COLORS[method], label=LABELS[method])
            axis.set(xscale="log", yscale="log", xlabel="Group size G", title=title)
    axes[0].legend(fontsize=9)
    save_figure(figure, directory, "bias_variance_mse")

    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for scenario, marker, color in [("multilevel", "o", "#BB4C39"), ("continuous", "s", "#355C7D"), ("binary", "^", "#188577")]:
        series = [row for row in rows if row["scenario"] == scenario and row["method"] == "standardized"]
        sizes = [row["group_size"] for row in series]
        axes[0].plot(sizes, [row["cosine_of_mean"] for row in series], marker+"-", label=scenario, color=color)
        axes[1].plot(sizes, [row["mean_norm_ratio"] for row in series], marker+"-", color=color)
        axes[2].plot(sizes, [row["zero_group_fraction"] for row in series], marker+"-", color=color)
    for axis, title in zip(axes, ["Direction: cosine with g", "Magnitude: norm ratio to g", "Constant-reward groups"]):
        axis.set(xscale="log", xlabel="Group size G", title=title)
    axes[0].set_ylim(0.975, 1.001)
    axes[0].legend(fontsize=9)
    save_figure(figure, directory, "normalization")


def run(groups: int, seed: int, output: Path) -> None:
    """Generate all artifacts from actual iid response groups."""
    if groups < 2:
        raise ValueError("at least two Monte Carlo groups are needed")
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    logits = np.log([0.2, 0.3, 0.5])
    sizes = [2, 4, 8, 16, 32, 64]
    scenarios = [("multilevel", [0.0, 1.0, 4.0], 0.0), ("continuous", [0.0, 1.0, 4.0], 0.7), ("binary", [0.0, 0.0, 1.0], 0.0)]
    rows: List[Dict[str, Any]] = []
    checks: List[Dict[str, Any]] = []
    for scenario_index, (scenario, rewards, noise) in enumerate(scenarios):
        bandit = CategoricalBandit(np.array(rewards), noise)
        target = bandit.exact_gradient(logits)
        target_norm_squared = float(target @ target)
        for group_size in sizes:
            configuration_seed = np.random.SeedSequence([seed, scenario_index, group_size])
            actions, outcomes = bandit.sample(logits, groups, group_size, np.random.default_rng(configuration_seed))
            zero_fraction = float(np.mean(np.all(outcomes == outcomes[:, :1], axis=1)))
            for method in METHODS:
                estimates = estimate(logits, actions, outcomes, method)
                mean = estimates.mean(axis=0)
                covariance = np.cov(estimates, rowvar=False, ddof=1)
                standard_error = np.sqrt(np.diag(covariance) / groups)
                bias = mean-target
                projection = estimates @ target / target_norm_squared
                row: Dict[str, Any] = {
                    "scenario": scenario, "method": method, "group_size": group_size,
                    "groups": groups, "responses": groups*group_size, "seed": seed,
                    "noise_std": noise, "ddof": 0, "zero_group_fraction": zero_fraction,
                    "bias_norm": float(np.linalg.norm(bias)), "variance_trace": float(np.trace(covariance)),
                    "mse": float(np.mean(np.sum((estimates-target)**2, axis=1))),
                    "variance_per_response_budget": float(group_size*np.trace(covariance)),
                    "mc_mean_mse_plugin": float(bias @ bias + np.trace(covariance)/groups),
                    "projection_scale": float(projection.mean()), "projection_se": float(projection.std(ddof=1)/np.sqrt(groups)),
                    "cosine_of_mean": cosine(mean, target), "mean_norm_ratio": float(np.linalg.norm(mean)/np.linalg.norm(target)),
                }
                expectation = None
                if method != "standardized":
                    expectation = target * ((group_size-1)/group_size if method == "centered" else 1)
                elif not noise and group_size <= 8:
                    expectation, _ = exact_moments(logits, rewards, group_size, method)
                for coordinate in range(target.size):
                    row[f"target_{coordinate}"] = float(target[coordinate])
                    row[f"mean_{coordinate}"] = float(mean[coordinate])
                    row[f"se_{coordinate}"] = float(standard_error[coordinate])
                    row[f"ci_lower_{coordinate}"] = float(mean[coordinate]-1.96*standard_error[coordinate])
                    row[f"ci_upper_{coordinate}"] = float(mean[coordinate]+1.96*standard_error[coordinate])
                    row[f"theory_mean_{coordinate}"] = float(expectation[coordinate]) if expectation is not None else ""
                if expectation is not None:
                    row["max_abs_z_vs_theory"] = float(np.max(np.abs(mean-expectation)/standard_error))
                else:
                    row["max_abs_z_vs_theory"] = ""
                if method == "loo":
                    theoretical_covariance = loo_covariance(logits, rewards, group_size, noise)
                    checks.append({"scenario": scenario, "group_size": group_size,
                                   "covariance_max_abs_error": float(np.max(np.abs(covariance-theoretical_covariance)))})
                rows.append(row)
    with (output / "metrics.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    exact_mean, exact_covariance = exact_moments(logits, [0, 1, 4], 2, "standardized")
    target = CategoricalBandit(np.array([0, 1, 4])).exact_gradient(logits)
    equal_checks = {method: float(np.linalg.norm(estimate(logits, np.array([[0, 1, 2]]), np.full((1, 3), 0.1), method))) for method in METHODS}
    summary = {
        "seed": seed, "groups_per_configuration": groups, "group_sizes": sizes,
        "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "probabilities": probabilities(logits).tolist(), "gradient": target.tolist(),
        "standardized_G2_exact_mean": exact_mean.tolist(),
        "standardized_G2_exact_covariance": exact_covariance.tolist(),
        "standardized_G2_exact_cosine": cosine(exact_mean, target),
        "equal_group_gradient_norms": equal_checks, "loo_covariance_checks": checks,
        "max_abs_z_over_verified_means": max(float(row["max_abs_z_vs_theory"]) for row in rows if row["max_abs_z_vs_theory"] != ""),
        "uncertainty": "Pointwise normal 95% component intervals across independent groups; no simultaneous-coverage claim.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="ascii")
    make_figures(rows, figures)
    centered = next(row for row in rows if row["scenario"] == "multilevel" and row["method"] == "centered" and row["group_size"] == 2)
    loo = next(row for row in rows if row["scenario"] == "multilevel" and row["method"] == "loo" and row["group_size"] == 2)
    macros = (
        f"\\newcommand{{\\MCGroups}}{{{groups:,}}}\n"
        f"\\newcommand{{\\CenteredScale}}{{{centered['projection_scale']:.4f}}}\n"
        f"\\newcommand{{\\CenteredSE}}{{{centered['projection_se']:.4f}}}\n"
        f"\\newcommand{{\\LOOScale}}{{{loo['projection_scale']:.4f}}}\n"
        f"\\newcommand{{\\LOOSE}}{{{loo['projection_se']:.4f}}}\n"
        f"\\newcommand{{\\ExactCosine}}{{{summary['standardized_G2_exact_cosine']:.5f}}}\n"
    )
    (output / "slide_metrics.tex").write_text(macros, encoding="ascii")
    report = ["# Numerical Verification", "", f"Seed: {seed}. Independent groups per configuration: {groups:,}.", "",
              "All values below were generated by the experiment script, not entered manually.", "",
              "| Scenario | Method | G | Projection scale | SE | Bias norm (MC) | Covariance trace | MSE | Cosine of MC mean |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        if row["group_size"] in (2, 8, 64):
            report.append(f"| {row['scenario']} | {row['method']} | {row['group_size']} | {row['projection_scale']:.5f} | {row['projection_se']:.5f} | {row['bias_norm']:.5f} | {row['variance_trace']:.5f} | {row['mse']:.5f} | {row['cosine_of_mean']:.5f} |")
    report += ["", "## Interpretation and limits", "",
               "Projection scale is <mean, g>/||g||^2; its SE is computed from group projections.",
               "Bias norm is a noisy plug-in diagnostic, not an unbiased estimate of true bias norm.",
               "Covariance trace is the variance of ONE group, not of the Monte Carlo mean.",
               "MSE uses mean squared Euclidean error of individual group gradients against g.",
               "For fixed total response budget B, variance of averaged groups is G*trace(Cov)/B.",
               "The mc_mean_mse_plugin column retains squared bias and is not an unbiased risk estimate.",
               "Standardized estimates are compared against raw reward gradients to expose target changes; reward units differ.",
               "Component SEs and pointwise 95% normal intervals are in metrics.csv; no simultaneous inference is claimed.",
               f"Largest absolute coordinate z-score against available theoretical means: {summary['max_abs_z_over_verified_means']:.3f}.",
               f"Exact multilevel G=2 standardized mean: {exact_mean.tolist()}, cosine={summary['standardized_G2_exact_cosine']:.6f}.",
               "No learning curves, model-quality benchmarks, GPU, or full PPO/GRPO training are involved."]
    (output / "verification.md").write_text("\n".join(report)+"\n", encoding="ascii")
    print(json.dumps({key: value for key, value in summary.items() if key != "loo_covariance_checks"}, indent=2))


def main() -> None:
    """Parse the reproducible experiment configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=2201)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    arguments = parser.parse_args()
    run(arguments.groups, arguments.seed, arguments.output)


if __name__ == "__main__":
    main()