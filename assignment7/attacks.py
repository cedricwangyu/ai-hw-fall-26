"""Untargeted white-box Linf attacks in raw [0, 1] pixel space."""

import math

import torch
from torch.nn import functional as functional


def attack(model, images, labels, method, epsilon, steps=20, alpha=None,
           decay=1.0, random_start=True):
    if method not in ("fgsm", "pgd", "mifgsm"):
        raise ValueError("method must be fgsm, pgd, or mifgsm")
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be finite and in [0, 1]")
    if steps < 1:
        raise ValueError("steps must be positive")
    if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("alpha must be finite and positive")
    if not math.isfinite(decay) or decay < 0:
        raise ValueError("decay must be finite and nonnegative")
    if model.training:
        raise ValueError("Call model.eval() before generating attacks")
    original = images.detach()
    if epsilon == 0:
        return original.clone()
    iterations = 1 if method == "fgsm" else steps
    step_size = epsilon if method == "fgsm" else (
        alpha if alpha is not None else epsilon / steps * 2.5
    )
    adversarial = original.clone()
    if method == "pgd" and random_start:
        adversarial = (original + torch.empty_like(original).uniform_(
            -epsilon, epsilon
        )).clamp(0, 1)
    momentum = torch.zeros_like(original)
    with torch.enable_grad():
        for _ in range(iterations):
            adversarial = adversarial.detach().requires_grad_(True)
            loss = functional.cross_entropy(model(adversarial), labels)
            gradient = torch.autograd.grad(loss, adversarial)[0]
            if method == "mifgsm":
                scale = gradient.abs().flatten(1).mean(1).view(-1, 1, 1, 1)
                momentum = decay * momentum + gradient / scale.clamp_min(1e-12)
                gradient = momentum
            adversarial = adversarial.detach() + step_size * gradient.sign()
            delta = (adversarial - original).clamp(-epsilon, epsilon)
            adversarial = (original + delta).clamp(0, 1)
    return adversarial.detach()


def attack_metrics(clean_predictions, adversarial_predictions, labels):
    clean_correct = clean_predictions.eq(labels)
    adversarial_correct = adversarial_predictions.eq(labels)
    eligible = int(clean_correct.sum().item())
    successes = int((clean_correct & ~adversarial_correct).sum().item())
    return {
        "test_examples": labels.numel(),
        "clean_correct": eligible,
        "clean_accuracy": eligible / labels.numel(),
        "adversarial_correct": int(adversarial_correct.sum().item()),
        "adversarial_accuracy": adversarial_correct.float().mean().item(),
        "successful_attacks": successes,
        "attack_success_rate": successes / eligible if eligible else None,
    }