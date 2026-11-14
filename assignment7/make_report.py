"""Generate an English report, plots, CSV, and PDF from measured results."""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.backends.backend_pdf import PdfPages

from common import ROOT

NAMES = {"fgsm": "FGSM", "pgd": "PGD", "mifgsm": "MI-FGSM"}
COLORS = {"fgsm": "#227c9d", "pgd": "#d1495b", "mifgsm": "#588157"}


def percent(value):
    return "N/A" if value is None else f"{100 * value:.2f}%"


def comparison(report, destination):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for method in dict.fromkeys(row["method"] for row in report["rows"]):
        rows = sorted([row for row in report["rows"] if row["method"] == method],
                      key=lambda row: row["epsilon"])
        for axis, key in zip(axes, ("adversarial_accuracy", "attack_success_rate")):
            axis.plot([row["epsilon"] for row in rows],
                      [float("nan") if row[key] is None else 100 * row[key] for row in rows],
                      "o-", label=NAMES[method], color=COLORS[method], linewidth=2)
    axes[0].axhline(100 * report["clean_accuracy"], color="#777777", linestyle=":",
                   label=f"Clean: {percent(report['clean_accuracy'])}")
    for axis, title in zip(axes, ("Recognition after attack", "Attack success on clean-correct images")):
        axis.set(xlabel="L-infinity budget (raw pixel scale)", ylabel="Rate (%)",
                 title=title, ylim=(-2, 103))
        axis.grid(alpha=0.2)
        axis.legend(fontsize=9)
    figure.tight_layout()
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def example_grid(examples, destination):
    if not examples:
        return False
    budgets = sorted(set(example["epsilon"] for example in examples))
    epsilon = min(budgets, key=lambda budget: abs(budget - 0.2))
    methods = [method for method in NAMES if any(
        example["method"] == method and example["epsilon"] == epsilon for example in examples)]
    figure, axes = plt.subplots(len(methods), 6, figsize=(12, 2.6 * len(methods)), squeeze=False)
    for row_index, method in enumerate(methods):
        selected = [example for example in examples
                    if example["method"] == method and example["epsilon"] == epsilon][:2]
        for axis in axes[row_index]:
            axis.axis("off")
        for example_index, example in enumerate(selected):
            offset = example_index * 3
            clean, adversarial = example["image"].squeeze(), example["adversarial"].squeeze()
            axes[row_index, offset].imshow(clean, cmap="gray", vmin=0, vmax=1)
            axes[row_index, offset].set_title(f"{NAMES[method]}: true {example['label']}", fontsize=10)
            axes[row_index, offset + 1].imshow(adversarial - clean, cmap="coolwarm",
                                              vmin=-epsilon, vmax=epsilon)
            axes[row_index, offset + 1].set_title("Delta (contrast enhanced)", fontsize=9)
            axes[row_index, offset + 2].imshow(adversarial, cmap="gray", vmin=0, vmax=1)
            axes[row_index, offset + 2].set_title(f"Attacked: pred {example['prediction']}", fontsize=10)
    figure.suptitle(f"Successful attacks only | epsilon = {epsilon:g} | delta colors: [-epsilon, +epsilon]",
                   fontsize=12)
    figure.tight_layout(h_pad=2.2, rect=(0, 0, 1, 0.94))
    figure.savefig(destination, dpi=180)
    plt.close(figure)
    return True


def text_slide(pdf, title, subtitle, paragraphs):
    figure = plt.figure(figsize=(12.8, 7.2), facecolor="#fcfcfa")
    figure.text(0.07, 0.88, title, fontsize=28, fontweight="bold", color="#183a37")
    figure.text(0.07, 0.79, subtitle, fontsize=14, color="#526361")
    for index, paragraph in enumerate(paragraphs):
        figure.text(0.08, 0.66 - index * 0.115, paragraph, fontsize=16,
                    color="#253332", va="top", linespacing=1.5)
    figure.text(0.07, 0.045, "ASSIGNMENT 7.1  /  ATTACK MNIST RECOGNITION", fontsize=9, color="#526361")
    pdf.savefig(figure)
    plt.close(figure)


def image_slide(pdf, title, subtitle, image):
    figure = plt.figure(figsize=(12.8, 7.2), facecolor="#fcfcfa")
    figure.text(0.06, 0.91, title, fontsize=27, fontweight="bold", color="#183a37")
    figure.text(0.06, 0.84, subtitle, fontsize=12, color="#526361")
    axis = figure.add_axes((0.045, 0.045, 0.91, 0.74))
    axis.imshow(plt.imread(image))
    axis.axis("off")
    pdf.savefig(figure)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--report", type=Path, default=ROOT / "RESULTS.md")
    parser.add_argument("--pdf", type=Path, default=ROOT / "presentation.pdf")
    args = parser.parse_args()
    report = json.loads((args.output_dir / "results.json").read_text())
    examples_path = args.output_dir / "examples.pt"
    examples = torch.load(examples_path, map_location="cpu", weights_only=True) if examples_path.exists() else []
    comparison(report, args.output_dir / "attack_comparison.png")
    has_examples = example_grid(examples, args.output_dir / "adversarial_examples.png")
    with (args.output_dir / "results.csv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    provenance = report.get("training_provenance") or {}
    comparison_link = Path(os.path.relpath(args.output_dir / "attack_comparison.png",
                                          args.report.parent)).as_posix()
    examples_link = Path(os.path.relpath(args.output_dir / "adversarial_examples.png",
                                        args.report.parent)).as_posix()
    source_note = (
        "The existing assignment4 augmented CNN checkpoint was imported, not retrained. "
        "Its training code uses 55,000 official training examples and 5,000 training-split "
        "validation examples; no test images are used for fitting or checkpoint selection."
        if provenance.get("mode") == "imported_existing_trained_checkpoint" else
        "See training_provenance.json for model fitting and checkpoint provenance."
    )
    lines = [
        "# Assignment 7.1: Attack MNIST Recognition", "", "## Experiment", "",
        source_note, "",
        f"- Evaluation: {report['test_examples']:,} official MNIST test images ({report['subset']}).",
        f"- Clean recognition: **{percent(report['clean_accuracy'])}** "
        f"({report['clean_correct']:,}/{report['test_examples']:,}).",
        f"- Checkpoint epoch: {report['checkpoint_epoch']}; seed: {report['seed']}.",
        f"- Device: {report['environment']['device']}; PyTorch: {report['environment']['torch']}.",
        f"- Checkpoint SHA-256: `{report['checkpoint_sha256']}`.",
        "- Threat model: untargeted, white-box, cross-entropy maximization, L-infinity constraint.",
        "- Budgets are measured in raw [0,1] pixels, not normalized model input.",
        "- PGD uses one random start; MI-FGSM starts clean and uses momentum decay 1.0 by default.",
        "- Iterative alpha defaults to 2.5 * epsilon / steps; exact per-row settings are in JSON/CSV.",
        "", "## Metrics", "",
        "Clean accuracy = correct clean predictions / all test images.", "",
        "Adversarial accuracy = correct adversarial predictions / all test images.", "",
        "ASR = originally correct images made incorrect / originally correct images. "
        "Original errors are excluded from the ASR denominator. ASR is undefined (null) "
        "when the model has no correct clean predictions. "
        "ASR is not generally 1 minus adversarial accuracy.", "",
        "## Measured Results", "",
        "| Method | Epsilon | Steps | Adversarial Accuracy | Successes / Eligible | ASR | Max Linf |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        lines.append(f"| {NAMES[row['method']]} | {row['epsilon']:g} | {row['steps']} | "
                     f"{percent(row['adversarial_accuracy'])} | "
                     f"{row['successful_attacks']}/{row['clean_correct']} | "
                     f"{percent(row['attack_success_rate'])} | {row['observed_max_linf']:.6f} |")
    lines.extend([
        "", f"![Recognition and ASR]({comparison_link})", "",
        "## Interpretation and Limitations", "",
        "Compare methods at the same epsilon; larger budgets allow more visible changes. "
        "High clean accuracy alone does not demonstrate adversarial robustness. "
        "Iterative attacks can search for damaging perturbations more effectively than one gradient step.", "",
        "These are empirical results for one checkpoint and one attack seed, not certified robustness. "
        "PGD uses a single restart and reports its final iterate; multiple restarts or best-iterate "
        "selection can produce stronger attacks. MI-FGSM is not guaranteed to beat PGD. "
        "No defenses, transfer attacks, targeted attacks, or adversarial training are evaluated. "
        "The epsilon sweep evaluates robustness; it is not used to select the classifier checkpoint.", "",
        "The example gallery deliberately shows successful attacks, not a random sample. "
        "Clean and attacked images use the same [0,1] grayscale; signed perturbations use "
        "an enhanced diverging color scale from -epsilon to +epsilon. "
        "Perturbations at epsilon=0.2 or 0.3 should not be claimed to be invisible.", "",
    ])
    if has_examples:
        lines.extend([f"![Successful adversarial examples]({examples_link})", ""])
    lines.extend([
        "## Reproduction", "", "See README.md for training, evaluation, and report commands. "
        "The standalone training implementation is included even though this run reuses a trained model. "
        "JSON contains software versions, seed, attack settings, counts, timing, and weight hash. "
        "Small device-dependent numerical differences are possible, especially with MPS.", "",
    ])
    args.report.write_text("\n".join(lines))
    nonzero = [row for row in report["rows"] if row["epsilon"] > 0]
    focus_budget = min((row["epsilon"] for row in nonzero),
                       key=lambda budget: abs(budget - 0.2)) if nonzero else 0
    focus = [row for row in report["rows"] if row["epsilon"] == focus_budget]
    with PdfPages(args.pdf) as pdf:
        text_slide(pdf, "Attack MNIST Recognition", "Assignment 7.1 | White-box adversarial examples", [
            f"Clean recognition: {percent(report['clean_accuracy'])}",
            f"Evaluation: {report['test_examples']:,} official test images",
            "Methods: FGSM, PGD / iterative FGSM, momentum iterative FGSM",
            "Question: does high clean accuracy imply adversarial robustness?",
        ])
        text_slide(pdf, "Experimental Protocol", "Separate model development from robustness evaluation", [
            "Model: four convolution layers, batch normalization, dropout, two FC layers",
            "Training: official train split only; checkpoint chosen on validation split",
            "Existing assignment4 weights reused; no new full training run"
            if provenance.get("mode") == "imported_existing_trained_checkpoint"
            else "Training details recorded in training_provenance.json",
            f"Test split: {report['test_examples']:,} images; untargeted white-box attacks",
            "Raw pixel budgets; normalization is inside the differentiable model",
        ])
        text_slide(pdf, "Three Gradient Attacks", "All attacks maximize cross-entropy against the true label", [
            "FGSM: one step in the sign of the input gradient",
            "PGD: random initialization, repeated gradient steps, budget projection",
            "I-FGSM: use PGD with random start disabled",
            "MI-FGSM: accumulate mean-absolute-normalized gradients with momentum",
            "Every step is projected to the Linf ball and clipped to [0,1]",
        ])
        text_slide(pdf, "Measure the Right Denominator", "Do not count errors already present before the attack", [
            "Clean accuracy = clean-correct / all test images",
            "Adversarial accuracy = adversarial-correct / all test images",
            "ASR = clean-correct AND adversarial-wrong / clean-correct",
            f"Eligible samples in this run: {report['clean_correct']:,}",
            "At epsilon = 0, ASR must be 0 whenever eligible samples exist",
        ])
        image_slide(pdf, "Accuracy Falls as the Budget Grows", "Measured on the official test split; identical clean checkpoint for all methods",
                    args.output_dir / "attack_comparison.png")
        if has_examples:
            image_slide(pdf, "Successful Adversarial Examples", "Selected successes only; delta is contrast enhanced, not displayed at its natural intensity",
                        args.output_dir / "adversarial_examples.png")
        text_slide(pdf, f"Results at Epsilon = {focus_budget:g}", "Same perturbation budget, different attack algorithms", [
            f"{NAMES[row['method']]}: accuracy {percent(row['adversarial_accuracy'])}; "
            f"ASR {percent(row['attack_success_rate'])}" for row in focus
        ] + ["High clean accuracy does not establish adversarial robustness."])
        text_slide(pdf, "Limits and Reproducibility", "Empirical attack evaluation, not a robustness certificate", [
            "One checkpoint, one seed, and one PGD restart; no defense evaluated",
            "No guarantee that final-iterate PGD finds the strongest perturbation",
            "Large pixel budgets can cause visible changes",
            "Code + JSON/CSV + figures + checkpoint hash preserve the experiment",
            "Run: train.py, test.py, make_report.py; automated checks: pytest",
        ])
    print(f"Wrote {args.report}, {args.pdf}, plots, and CSV")


if __name__ == "__main__":
    main()