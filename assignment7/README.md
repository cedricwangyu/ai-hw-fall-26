# Assignment 7.1: Attack MNIST Recognition

A standalone PyTorch implementation of untargeted white-box FGSM, PGD/I-FGSM,
and momentum iterative FGSM (MI-FGSM), with measured MNIST test results and a
generated PDF presentation. No GitHub creation or upload is performed.

## Submitted Artifacts

- [RESULTS.md](RESULTS.md): full measured results, metric definitions, and limitations.
- [presentation.pdf](presentation.pdf): eight-slide English presentation.
- [outputs/results.json](outputs/results.json): counts, rates, settings, environment, and weight hash.
- [outputs/results.csv](outputs/results.csv): tabular attack results.
- [outputs/attack_comparison.png](outputs/attack_comparison.png): accuracy and ASR curves.
- [outputs/adversarial_examples.png](outputs/adversarial_examples.png): selected successful attacks.
- [outputs/training_provenance.json](outputs/training_provenance.json): checkpoint origin.

## Setup

Python 3.9+ is required. Run commands from `assignment7`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`--device auto` selects CUDA, then Apple MPS, then CPU. Override with
`--device cpu`, `--device mps`, or `--device cuda`. Data is downloaded into
`data/` by default. When working in this repository, `--data-dir ../assignment4/data`
reuses the already downloaded MNIST files without changing the train/test split.

## Reproduce from Scratch

```bash
python train.py --epochs 10
python test.py
python make_report.py
python -m pytest -q
```

Training uses 55,000 official training images and 5,000 training-split validation
images, with optional train-only affine/perspective augmentation. AdamW uses
learning rate 0.001, weight decay 0.0001, and a cosine learning-rate schedule.
Only validation accuracy selects the checkpoint. The official 10,000-image
test split is never used for training or checkpoint selection. Use
`--no-augmentation` for an unaugmented model.

The model has four convolution layers (32, 32, 64, 64 channels), batch
normalization, ReLU, max pooling, dropout, and a 128-unit fully connected layer.
Normalization `(image - 0.1307) / 0.3081` happens inside `forward`, so input
gradients propagate correctly while attack budgets remain in raw pixel units.

## Reproduce the Included Run

The included results attack the user's already trained **assignment4 augmented
CNN**, not a newly trained assignment7 model. Its clean test accuracy is 99.54%.
The compatible architecture and all training code are included locally; there
are no runtime imports from assignment4.

From this repository:

```bash
python train.py --import-checkpoint ../assignment4/outputs/augmented/best_model.pt
python test.py --data-dir ../assignment4/data
python make_report.py
```

Import validates and copies the weights, and records the source, epoch, seed,
validation accuracy, and SHA-256 in the provenance file. This is reuse of an
existing trained model, not an additional training experiment. On a standalone
clone without assignment4, use the from-scratch commands instead; numerical
results from a newly trained model need not match the included checkpoint.

## Attack Settings and Metrics

The default sweep evaluates epsilon `0, 0.05, 0.1, 0.2, 0.3` on all 10,000
test images. FGSM takes one step of size epsilon. PGD and MI-FGSM take 20
steps with `alpha = 2.5 * epsilon / steps`. PGD uses one uniform random start;
MI-FGSM starts at the clean input and uses momentum decay 1.0. All methods
maximize cross-entropy using the true label, run in evaluation mode, project
to the original input's L-infinity ball, and clip pixels to `[0,1]`.

For raw pixels `x`, true labels `y`, loss `L`, and `sign` applied elementwise:

- FGSM: `x_adv = clip(x + epsilon * sign(grad_x L), 0, 1)`.
- PGD: repeatedly take `alpha * sign(grad_x L)` and project to the allowed set.
- MI-FGSM: `g = decay * g + grad / mean(abs(grad))`, then step along `sign(g)`
  and project. The normalization is per image with a small denominator floor.

Recognition rate before attack is clean accuracy. Adversarial accuracy uses
all test images. **ASR = number of clean-correct images made incorrect /
number of clean-correct images**. Original mistakes are excluded; the program
returns JSON `null` for ASR if no clean-correct examples exist. Consequently,
ASR should not be calculated as `1 - adversarial_accuracy`.

To run I-FGSM (iterative FGSM without random initialization):

```bash
python test.py --methods pgd --no-random-start --output-dir outputs/ifgsm
```

The method key remains `pgd`; `random_start: false` distinguishes I-FGSM in
the saved metadata. Use `--alpha`, `--steps`, `--decay`, `--epsilons`, and
`--seed` to change attack parameters. Comparisons should keep budgets and
iterative settings fixed. These final-iterate, single-seed attacks are not
robustness certificates; best-iterate selection and multiple restarts could
increase measured ASR. Test sweeps are for analysis, not classifier selection.

## Quick Validation

```bash
python -m pytest -q
python train.py --epochs 1 --limit-train 256 --validation-size 64 --output-dir outputs/training_smoke
python test.py --checkpoint outputs/training_smoke/best_model.pt --limit-test 32 --steps 2 --epsilons 0 0.1 --output-dir outputs/training_smoke
```

Smoke runs are deliberately tiny and are **not** the submitted performance
results. A test limit uses the first N official test examples, not a random or
balanced subset. Main output paths are anchored to this directory. Custom
relative paths are relative to the current working directory.

Tests cover FGSM's analytic direction, pixel clipping, L-infinity budgets,
zero epsilon, ASR eligibility, undefined ASR, invalid epsilon, zero momentum
gradients, differentiable normalization, model state preservation during
attacks/validation, and optimizer updates during training.

## Files and Submission

- `train.py`: training, validation, checkpoint selection, and explicit weight import.
- `test.py`: clean and adversarial evaluation; writes intermediate completed rows.
- `attacks.py`: FGSM, PGD/I-FGSM, MI-FGSM, and conditional ASR.
- `model.py`, `common.py`: model, raw-pixel data loading, seed/device utilities.
- `make_report.py`: Markdown, CSV, charts, and PDF generation from actual measurements.
- `tests/`: automated checks.

For a custom evaluation, keep its report separate from the main results:

```bash
python make_report.py --output-dir outputs/ifgsm --report outputs/ifgsm/RESULTS.md --pdf outputs/ifgsm/presentation.pdf
```

Checkpoints, cached data, and raw example tensors are ignored by Git; generated
JSON/CSV, PNG, Markdown, and the PDF are intended to be included. Training and
evaluation can regenerate ignored files. Report generation needs `examples.pt`
only for the gallery; other report artifacts can be regenerated from JSON.
No website is required by the assignment beyond the repository URL. Submit
the repository URL after publishing these files, and use the PDF for the
optional in-person presentation.

## References

- [MNIST dataset](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)
- [Goodfellow et al., Explaining and Harnessing Adversarial Examples (FGSM)](https://arxiv.org/abs/1412.6572)
- [Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks (PGD)](https://arxiv.org/abs/1706.06083)
- [Dong et al., Boosting Adversarial Attacks with Momentum (MI-FGSM)](https://arxiv.org/abs/1710.06081)