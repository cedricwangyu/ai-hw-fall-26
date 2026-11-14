"""Train on MNIST train only, or explicitly import an existing trained model."""

import argparse
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Subset

from common import ROOT, dataset, file_hash, loader, save_json, setup
from model import MnistCNN, load_model


def run_epoch(model, batches, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in batches:
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.numel()
            correct += logits.argmax(1).eq(labels).sum().item()
            total += labels.numel()
    return {"loss": total_loss / total, "accuracy": correct / total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--import-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-augmentation", action="store_true")
    args = parser.parse_args()
    device = setup(args.seed, args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / "best_model.pt"
    if args.import_checkpoint:
        _, checkpoint = load_model(args.import_checkpoint, device)
        if args.import_checkpoint.resolve() == target.resolve():
            parser.error("Import source and destination must differ")
        shutil.copyfile(args.import_checkpoint, target)
        save_json(args.output_dir / "training_provenance.json", {
            "mode": "imported_existing_trained_checkpoint",
            "source": str(args.import_checkpoint), "sha256": file_hash(target),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "validation_accuracy": checkpoint.get("validation_accuracy"),
            "augmentation": checkpoint.get("augmentation"),
            "training_seed": checkpoint.get("seed"),
            "note": "Trained previously in assignment4; not retrained in assignment7.",
        })
        print(f"Imported trained checkpoint to {target}", flush=True)
        return
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    plain = dataset(args.data_dir, train=True)
    augmented = dataset(args.data_dir, train=True, augment=not args.no_augmentation)
    size = len(plain) if args.limit_train is None else args.limit_train
    if not 0 < args.validation_size < size <= len(plain):
        parser.error("Require 0 < validation-size < limit-train <= 60000")
    indices = torch.randperm(len(plain), generator=torch.Generator().manual_seed(args.seed))[:size]
    validation = loader(Subset(plain, indices[:args.validation_size].tolist()), args.batch_size)
    training = loader(Subset(augmented, indices[args.validation_size:].tolist()),
                      args.batch_size, shuffle=True, seed=args.seed)
    model = MnistCNN(args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, training, device, optimizer)
        validation_metrics = run_epoch(model, validation, device)
        scheduler.step()
        history.append({"epoch": epoch, "train": train_metrics, "validation": validation_metrics})
        print(f"Epoch {epoch}: train={train_metrics['accuracy']:.4f}, "
              f"validation={validation_metrics['accuracy']:.4f}", flush=True)
        if validation_metrics["accuracy"] > best:
            best = validation_metrics["accuracy"]
            torch.save({"model_state": model.state_dict(), "dropout": args.dropout,
                        "epoch": epoch, "validation_accuracy": best,
                        "augmentation": not args.no_augmentation, "seed": args.seed}, target)
        save_json(args.output_dir / "history.json", history)
    save_json(args.output_dir / "training_provenance.json", {
        "mode": "trained_from_scratch", "train_examples": len(training.dataset),
        "validation_examples": len(validation.dataset), "test_used_for_training": False,
        "sha256": file_hash(target), "epochs": args.epochs, "seed": args.seed,
        "device": str(device), "learning_rate": args.learning_rate,
        "batch_size": args.batch_size, "augmentation": not args.no_augmentation,
    })


if __name__ == "__main__":
    main()