"""Evaluate clean MNIST and FGSM, PGD/I-FGSM, and MI-FGSM attacks."""

import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torchvision

from attacks import attack, attack_metrics
from common import ROOT, file_hash, save_json, setup, test_loader as make_test_loader
from model import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/best_model.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--methods", nargs="+", choices=["fgsm", "pgd", "mifgsm"],
                        default=["fgsm", "pgd", "mifgsm"])
    parser.add_argument("--epsilons", nargs="+", type=float, default=[0, 0.05, 0.1, 0.2, 0.3])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--decay", type=float, default=1.0)
    parser.add_argument("--no-random-start", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit-test", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch-size must be positive")
    if any(not 0 <= epsilon <= 1 for epsilon in args.epsilons):
        parser.error("epsilons must be in [0, 1]")
    device = setup(args.seed, args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    model.requires_grad_(False)
    batches = make_test_loader(args.data_dir, args.batch_size, args.limit_test)
    cached, clean_all, labels_all = [], [], []
    start = time.perf_counter()
    for images, labels in batches:
        with torch.no_grad():
            predictions = model(images.to(device)).argmax(1).cpu()
        cached.append((images, labels, predictions))
        clean_all.append(predictions)
        labels_all.append(labels)
    clean_all, labels_all = torch.cat(clean_all), torch.cat(labels_all)
    clean_correct = int(clean_all.eq(labels_all).sum().item())
    print(f"Device={device}; clean={clean_correct}/{labels_all.numel()} "
          f"({clean_correct / labels_all.numel():.2%})", flush=True)
    provenance = args.checkpoint.parent / "training_provenance.json"
    report = {
        "protocol": "untargeted white-box Linf; raw pixels in [0,1]",
        "asr_definition": "clean-correct and adversarial-wrong / clean-correct",
        "split": "official MNIST test", "test_examples": labels_all.numel(),
        "subset": "first N official test examples" if args.limit_test else "full official test split",
        "clean_correct": clean_correct, "clean_accuracy": clean_correct / labels_all.numel(),
        "checkpoint_sha256": file_hash(args.checkpoint),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "training_provenance": json.loads(provenance.read_text()) if provenance.exists() else None,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "device": str(device)},
        "seed": args.seed, "batch_size": args.batch_size,
        "pgd_restarts": 1, "rows": [],
    }
    examples = []
    for method in dict.fromkeys(args.methods):
        for epsilon in sorted(set(args.epsilons)):
            setup(args.seed, str(device))
            attack_start = time.perf_counter()
            predictions_all, max_delta = [], 0.0
            captured = 0
            for images, labels, clean_predictions in cached:
                inputs, targets = images.to(device), labels.to(device)
                adversarial = attack(model, inputs, targets, method, epsilon,
                                     args.steps, args.alpha, args.decay,
                                     not args.no_random_start)
                with torch.no_grad():
                    predictions = model(adversarial).argmax(1).cpu()
                max_delta = max(max_delta, (adversarial - inputs).abs().max().item())
                if max_delta > epsilon + 1e-6:
                    raise RuntimeError("Attack exceeded its Linf budget")
                predictions_all.append(predictions)
                if epsilon > 0 and captured < 6:
                    successes = clean_predictions.eq(labels) & predictions.ne(labels)
                    for index in torch.where(successes)[0][:6 - captured].tolist():
                        examples.append({"method": method, "epsilon": epsilon,
                                         "image": images[index],
                                         "adversarial": adversarial[index].detach().cpu(),
                                         "label": int(labels[index]),
                                         "prediction": int(predictions[index])})
                        captured += 1
            metrics = attack_metrics(clean_all, torch.cat(predictions_all), labels_all)
            row = {"method": method, "epsilon": epsilon,
                   "steps": 1 if method == "fgsm" else args.steps,
                   "alpha": epsilon if method == "fgsm" else (
                       args.alpha if args.alpha is not None else epsilon / args.steps * 2.5),
                   "decay": args.decay if method == "mifgsm" else None,
                   "random_start": method == "pgd" and not args.no_random_start,
                   "observed_max_linf": max_delta, **metrics,
                   "seconds": time.perf_counter() - attack_start}
            report["rows"].append(row)
            report["total_seconds"] = time.perf_counter() - start
            save_json(args.output_dir / "results.json", report)
            torch.save(examples, args.output_dir / "examples.pt")
            asr = metrics["attack_success_rate"]
            asr_text = "undefined" if asr is None else f"{asr:.2%}"
            print(f"{method:7s} eps={epsilon:.2f}: "
                  f"accuracy={metrics['adversarial_accuracy']:.2%}, ASR={asr_text}, "
                  f"time={row['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()