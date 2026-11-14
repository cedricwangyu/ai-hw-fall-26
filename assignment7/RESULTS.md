# Assignment 7.1: Attack MNIST Recognition

## Experiment

The existing assignment4 augmented CNN checkpoint was imported, not retrained. Its training code uses 55,000 official training examples and 5,000 training-split validation examples; no test images are used for fitting or checkpoint selection.

- Evaluation: 10,000 official MNIST test images (full official test split).
- Clean recognition: **99.54%** (9,954/10,000).
- Checkpoint epoch: 10; seed: 42.
- Device: mps; PyTorch: 2.8.0.
- Checkpoint SHA-256: `15706dab6e4355192449fff38097d9d35d8fdde386dd85a2efd2c8ce356b059e`.
- Threat model: untargeted, white-box, cross-entropy maximization, L-infinity constraint.
- Budgets are measured in raw [0,1] pixels, not normalized model input.
- PGD uses one random start; MI-FGSM starts clean and uses momentum decay 1.0 by default.
- Iterative alpha defaults to 2.5 * epsilon / steps; exact per-row settings are in JSON/CSV.

## Metrics

Clean accuracy = correct clean predictions / all test images.

Adversarial accuracy = correct adversarial predictions / all test images.

ASR = originally correct images made incorrect / originally correct images. Original errors are excluded from the ASR denominator. ASR is undefined (null) when the model has no correct clean predictions. ASR is not generally 1 minus adversarial accuracy.

## Measured Results

| Method | Epsilon | Steps | Adversarial Accuracy | Successes / Eligible | ASR | Max Linf |
|---|---:|---:|---:|---:|---:|---:|
| FGSM | 0 | 1 | 99.54% | 0/9954 | 0.00% | 0.000000 |
| FGSM | 0.05 | 1 | 97.97% | 157/9954 | 1.58% | 0.050000 |
| FGSM | 0.1 | 1 | 93.36% | 618/9954 | 6.21% | 0.100000 |
| FGSM | 0.2 | 1 | 65.43% | 3411/9954 | 34.27% | 0.200000 |
| FGSM | 0.3 | 1 | 27.22% | 7232/9954 | 72.65% | 0.300000 |
| PGD | 0 | 20 | 99.54% | 0/9954 | 0.00% | 0.000000 |
| PGD | 0.05 | 20 | 96.90% | 264/9954 | 2.65% | 0.050000 |
| PGD | 0.1 | 20 | 74.73% | 2481/9954 | 24.92% | 0.100000 |
| PGD | 0.2 | 20 | 0.01% | 9953/9954 | 99.99% | 0.200000 |
| PGD | 0.3 | 20 | 0.00% | 9954/9954 | 100.00% | 0.300000 |
| MI-FGSM | 0 | 20 | 99.54% | 0/9954 | 0.00% | 0.000000 |
| MI-FGSM | 0.05 | 20 | 96.99% | 255/9954 | 2.56% | 0.050000 |
| MI-FGSM | 0.1 | 20 | 78.92% | 2062/9954 | 20.72% | 0.100000 |
| MI-FGSM | 0.2 | 20 | 0.43% | 9911/9954 | 99.57% | 0.200000 |
| MI-FGSM | 0.3 | 20 | 0.00% | 9954/9954 | 100.00% | 0.300000 |

![Recognition and ASR](outputs/attack_comparison.png)

## Interpretation and Limitations

Compare methods at the same epsilon; larger budgets allow more visible changes. High clean accuracy alone does not demonstrate adversarial robustness. Iterative attacks can search for damaging perturbations more effectively than one gradient step.

These are empirical results for one checkpoint and one attack seed, not certified robustness. PGD uses a single restart and reports its final iterate; multiple restarts or best-iterate selection can produce stronger attacks. MI-FGSM is not guaranteed to beat PGD. No defenses, transfer attacks, targeted attacks, or adversarial training are evaluated. The epsilon sweep evaluates robustness; it is not used to select the classifier checkpoint.

The example gallery deliberately shows successful attacks, not a random sample. Clean and attacked images use the same [0,1] grayscale; signed perturbations use an enhanced diverging color scale from -epsilon to +epsilon. Perturbations at epsilon=0.2 or 0.3 should not be claimed to be invisible.

![Successful adversarial examples](outputs/adversarial_examples.png)

## Reproduction

See README.md for training, evaluation, and report commands. The standalone training implementation is included even though this run reuses a trained model. JSON contains software versions, seed, attack settings, counts, timing, and weight hash. Small device-dependent numerical differences are possible, especially with MPS.
