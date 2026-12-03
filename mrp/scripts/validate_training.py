"""Check real policy-training artifacts, exact evaluations, and reproducibility."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any, Dict

import numpy as np

from experiments.train_bandit import ALGORITHMS, ESTIMATORS, SCENARIOS

ROOT = Path(__file__).resolve().parents[1]


def validate(directory: Path, reproduce: bool = False) -> Dict[str, Any]:
    """Verify every recorded seed rather than a selected checkpoint or curve."""
    summary = json.loads((directory / "summary.json").read_text(encoding="ascii"))
    with (directory / "runs.csv").open(encoding="ascii", newline="") as stream:
        runs = list(csv.DictReader(stream))
    assert len(runs) == summary["total_runs"]
    assert len(summary["summaries"]) == len(runs)//len(summary["seeds"])
    assert {row["algorithm"] for row in runs} == set(ALGORITHMS)
    maximum_evaluation_error = 0.0
    maximum_compensation_error = 0.0
    with np.load(directory / "trajectories.npz") as archive:
        for item in summary["summaries"]:
            prefix = f"{item['configuration']}__{item['algorithm']}__"
            logits = archive[prefix+"logits"]
            assert logits.shape == (len(summary["seeds"]), summary["updates"]+1, 3)
            np.testing.assert_array_equal(logits[:, 0], np.zeros((len(summary["seeds"]), 3)))
            assert np.any(logits[:, -1] != logits[:, 0]), "No actor parameter updates"
            weights = np.exp(logits-logits.max(axis=-1, keepdims=True))
            probabilities = weights/weights.sum(axis=-1, keepdims=True)
            means = np.array(SCENARIOS[item["scenario"]][0])
            exact = probabilities @ means
            measured = archive[prefix+"expected_rewards"]
            error = float(np.max(np.abs(exact-measured)))
            maximum_evaluation_error = max(maximum_evaluation_error, error)
            np.testing.assert_allclose(measured, exact, atol=1e-14, rtol=1e-14)
            np.testing.assert_allclose(archive[prefix+"optimal_probabilities"],
                                       probabilities[..., means == means.max()].sum(axis=-1), atol=1e-14)
            np.testing.assert_allclose(item["final_reward_mean"], measured[:, -1].mean(), atol=1e-14, rtol=1e-14)
            np.testing.assert_allclose(item["final_reward_se"], measured[:, -1].std(ddof=1)/np.sqrt(len(summary["seeds"])), rtol=1e-12)
            for seed_index, seed in enumerate(summary["seeds"]):
                record = next(row for row in runs if row["configuration"] == item["configuration"]
                              and row["algorithm"] == item["algorithm"] and int(row["seed"]) == seed)
                assert int(record["reward_samples"]) == summary["reward_samples_per_run"] == summary["updates"]*summary["batch_size"]
                assert int(record["actor_steps"]) == summary["updates"]*(1 if item["algorithm"] in ESTIMATORS else 4)
                assert float(record["final_reward"]) == measured[seed_index, -1]
                np.testing.assert_allclose(json.loads(record["final_probabilities"]), probabilities[seed_index, -1], atol=1e-14)
            if item["algorithm"] == "centered_compensated":
                loo = archive[f"{item['configuration']}__loo__logits"]
                error = float(np.max(np.abs(logits-loo)))
                maximum_compensation_error = max(maximum_compensation_error, error)
                np.testing.assert_allclose(logits, loo, atol=1e-11, rtol=1e-11)
            if item["algorithm"] in ("ppo", "grpo"):
                reference_kls = np.sum(probabilities*(np.log(probabilities)+np.log(3.)), axis=-1)
                np.testing.assert_allclose(archive[prefix+"reference_kls"], reference_kls, atol=1e-14)
                values = archive[prefix+"value_predictions"]
                if item["algorithm"] == "ppo":
                    assert np.any(values[:, -1] != 0), "No critic learning"
                else:
                    np.testing.assert_array_equal(values, np.zeros_like(values))
        for key in archive.files:
            assert np.isfinite(archive[key]).all(), f"Nonfinite trace: {key}"
    result: Dict[str, Any] = {"training_runs": len(runs), "seeds_per_setting": len(summary["seeds"]),
                              "equal_reward_budgets": True, "all_actor_runs_changed_parameters": True,
                              "ppo_critic_updated_grpo_has_no_critic": True,
                              "maximum_exact_evaluation_error": maximum_evaluation_error,
                              "maximum_compensated_centered_loo_error": maximum_compensation_error}
    if reproduce:
        with TemporaryDirectory(prefix="mrp-training-reproduction-") as temporary:
            target = Path(temporary)
            subprocess.run([sys.executable, "-m", "experiments.train_bandit", "--output", str(target),
                            "--seeds", str(len(summary["seeds"])), "--seed", str(summary["seeds"][0]),
                            "--updates", str(summary["updates"])], cwd=ROOT, check=True)
            names = ("runs.csv", "curves.csv", "final_metrics.csv", "summary.json", "report.md", "slide_metrics.tex")
            checksums = {}
            for name in names:
                before = hashlib.sha256((directory / name).read_bytes()).hexdigest()
                after = hashlib.sha256((target / name).read_bytes()).hexdigest()
                assert before == after, f"Training output changed: {name}"
                checksums[name] = before
            with np.load(directory / "trajectories.npz") as original, np.load(target / "trajectories.npz") as repeated:
                assert original.files == repeated.files
                for key in original.files:
                    np.testing.assert_array_equal(original[key], repeated[key])
            result["reproduction"] = {"all_csv_json_report_bytes_identical": True,
                                      "all_raw_training_arrays_identical": True, "sha256": checksums}
    return result


def main() -> None:
    """Validate the default training run and optionally execute the complete grid again."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    directory = ROOT / "results/training"
    result = validate(directory, args.reproduce)
    (directory / "validation.json").write_text(json.dumps(result, indent=2)+"\n", encoding="ascii")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()