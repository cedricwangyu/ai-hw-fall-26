# Validation Record

## Historical experiment and validation commands

Run from the project root using the configured project virtual environment:

```sh
python -m pytest -q
python -m experiments.verify_estimators --groups 100000 --seed 2201
python -m experiments.train_bandit
python -m scripts.validate_training --reproduce
python -m experiments.train_mujoco
python -m scripts.validate_mujoco_training --reproduce
tectonic -k --keep-logs presentation/presentation.tex
python scripts/validate_project.py --check-links --reproduce
```

## Evidence and boundaries

The machine-readable result is [validation.json](../results/validation.json).
The generated [contact sheet](../results/pdf_contact_sheet.png) and individual
page renders support visual inspection. Authored project text is ASCII English;
PDF glyph encoding and third-party environment files are not treated as authored
source text. Earlier experiments were completed locally; the finished project
is now published in the owner's public GitHub repository.

Tests cover exact categorical gradients, score identities, finite-sample mean
scaling, LOO covariance, binary normalization, a direction counterexample,
constant reward groups, extreme reward scales, random seed reproducibility,
clipping signs, finite-difference surrogate gradients, exact KL, sampled KL value
expectation, and KL-only updates for constant groups. The original fixed-policy
and objective suite has 29 tests; training adds 21 tests.
An additional conditional-expectation test distinguishes an all-equal sampled
group from an actually constant reward distribution.

The statistical experiment checks independent group means against available exact
means using component standard errors. Its largest absolute checked coordinate
z-score is about 2.58 across many checks. This is diagnostic evidence, not a
formal simultaneous hypothesis test. Same-seed CSV/JSON checksums are compared
by the validator's reproduction mode.

The PDF was actually compiled with Tectonic 0.17.0. The final compilation completed
without warnings. Automated checks require
12 pages, 16:9 dimensions, nonblank text, no text outside physical page bounds,
and valid source links (now public HTTPS links). These checks do not prove absence of all
visual overlap. All pages were reviewed in the rendered contact sheet, with
full-size checks of the covariance, numerical-results, and physical-illustration
pages. The original trade-off table was replaced with the requested physical
illustration, retaining trade-offs in the notes and full analysis. No remaining
truncation or overlap was observed. Figures were also inspected as raster renders.

## Actual training evidence

The [training validator](../results/training/validation.json) checked all 1,540
runs with twenty seeds per setting and 10,240 reward samples each. Every actor
changed its parameters. PPO-style also updated the scalar critic; GRPO-style
had no critic. Exact expected-reward evaluations agree with stored logits
with zero observed error. The maximum compensated-centered/LOO logit difference
is 8.88e-16. These are actual parameter updates, not fixed-policy sampling.

A full fresh training rerun reproduced all raw trajectory arrays exactly and
the CSV, summary JSON, report, and generated slide macros byte-for-byte.
Elapsed time is stored separately and is not required to reproduce. The
21 training tests include a manually checked sampled update, frozen-old-policy
and fixed-weight multi-epoch behavior, critic learning, reproducible improvement,
compensation equivalence, invalid inputs, and a complete small-grid export check.
See the [protocol](training.md) and [actual report](../results/training/report.md).

The earlier combined run passed 56 tests before actual MuJoCo learning was added.
Tectonic compiled
the new training slide without warnings, and artifact validation confirmed
12 pages, 600-second notes, ASCII English text, working local links, and unchanged
original estimator outputs. The training slide and sensitivity plots were
visually inspected after compilation; no text overflow or legend overlap
was observed. Training data and slide numbers are generated from the same run.

Training plots were visually inspected, including all three reward settings
and critic/KL/clipping diagnostics. Default GRPO-style clipping does not activate
on the displayed multilevel run; that fact is retained, not hidden. No clipping
benefit or general algorithm ranking is inferred. Matplotlib 3.9.4 emits upstream
Pyparsing deprecation warnings during the new plot-export test; these do not
fail tests and no dependency changes were made to suppress them.

## Actual MuJoCo training evidence

The requested physical training is now completed, not replaced by bandit training.
Twelve real runs train random neural actors on InvertedPendulum and Reacher,
using standard SB3 PPO and a critic-free continuous-control GRPO-style adaptation.
Each method/task has three training seeds and 65,536 actual transitions per run.
All actor weights changed, PPO critics changed, and all trained models are saved.
See the [protocol](mujoco_training.md), [results](../results/mujoco_training/report.md),
and [machine-readable validation](../results/mujoco_training/validation.json).

The validator loaded 24 initial/final models, independently replayed every one
of 480 held-out initial/final evaluations with exactly identical returns, and
checked identical paired initial actors, all 6456 complete grouped training
episodes, full initial-state hashes, standardized outcome weights, and exact
training budgets including incomplete-group discards. Actual simulator-pixel
motion was verified in each before/after panel; MP4 files decoded successfully.
A separate full retraining reproduced every final actor tensor exactly, and
the held-out evaluation CSV, learning-curve CSV, report, and slide macros
byte-for-byte. Runtime and checkpoint archive bytes are not asserted identical.

The physical training tests cover identical neural initialization, full-state
grouping, independent action samples, incomplete-group exclusion, actual actor
and PPO critic updates, saved-policy output equivalence, and equal trajectory
weighting for variable episode lengths. The PDF now shows actual MuJoCo learning
on slide 10. Pendulum's explicit 200-step cap and Reacher's modest, not-solved
improvement are stated in slides and report. This is not original token GRPO
or a statistically decisive benchmark. No best seed/checkpoint is selected.

Final combined verification passed **62 tests**: 29 original statistical/objective,
21 bandit-training, 6 fixed-policy MuJoCo, and 6 actual MuJoCo-training tests.
The new training slide compiled without warnings and was visually checked.
The presentation remains 12 pages and 600 seconds. All trained-viewer images
loaded in the integrated browser, and desktop/mobile layout checks found no
page-level horizontal overflow. Full retraining evidence is additionally retained
in [reproduction.json](../results/mujoco_training/reproduction.json), so a later
fast checkpoint-only validation does not erase it.

## Fixed-policy MuJoCo supplement

The requested InvertedPendulum and Reacher supplement uses real physics and
fixed stochastic feedback policies, not training. Six optional tests cover
identical full integration state, independent reproducible noise, bounded
actions, the score formula, centered/LOO scaling, and actual offscreen rendering.
Base-only installs skip the optional physics module tests.

`python -m scripts.validate_mujoco` reproduced every stored trajectory array
exactly, including observations, actions, rewards, times, state, positions,
and trajectory scores. It decoded MP4s and checked changing simulator pixels
in all four GIF panels, not just changing text. There are 81 Pendulum frames
and 51 Reacher frames. See the [machine-readable checks](../results/mujoco/validation.json)
and [protocol](mujoco_visualization.md). Media generation took about 5.2 seconds
in one actual run; this is not a training time or hardware-independent claim.

The PDF was recompiled warning-free after replacing the original physical
illustration on slide 10 with actual MuJoCo training, retaining 12 pages and
600-second notes. The original bandit artifacts
still reproduced byte-for-byte. The optional dependencies are listed separately
in [requirements-mujoco.txt](../requirements-mujoco.txt), not the base lock.

The VS Code embedded browser loaded local PNG/GIF assets but did not make local
file-protocol MP4s ready for playback. The viewer therefore uses GIF previews
by default and retains MP4 links. This playback limitation is distinct from
file integrity: FFmpeg successfully decoded the generated MP4s.

## External-link limitation

The automated GET checks succeeded for every collected external URL except
`https://joschu.net/blog/kl-approx.html`, which repeatedly reset the connection.
An independent curl request also failed. The URL is the real technical note
cited in DeepSeekMath; current accessibility from this environment could not be
confirmed. It is supplementary, not one of the five required original papers.
The KL identity is derived directly and tested here, so no result depends on
claiming that this failed request succeeded. Full per-URL HTTP status records
are preserved in the machine-readable validation result.

## Reproducibility

The default experiment was rerun multiple times. The validator confirmed
identical SHA-256 values for the CSV, numerical summary JSON, generated slide
macros, and verification report. The generated numerical artifacts use Python
3.9.6, NumPy 1.26.4, and Matplotlib 3.9.4 on macOS ARM64. The exact resolved
package versions are in [requirements-lock.txt](../requirements-lock.txt).
The experiment uses CPU only. Presentation metadata can change PDF binary bytes,
so PDF byte identity is not asserted.

## Final submission preparation

The project is publicly available at
[GitHub](https://github.com/cedricwangyu/ai-hw-fall-26/tree/main/mrp).
The [submission PDF](https://github.com/cedricwangyu/ai-hw-fall-26/blob/main/mrp/presentation/presentation.pdf)
identifies Yu Wang, Sofia University, Artificial Intelligence, December 2026;
its PDF author metadata is Yu Wang. The source, theoretical analysis, experiment
results, and MuJoCo media links are public HTTPS GitHub targets. Original paper
references and the separately labeled official upstream repository are retained.
The MuJoCo link opens the tracked media directory on GitHub, not an unhosted
HTML viewer requiring GitHub Pages.

Submission-only checks (no experiment or training reruns):

```sh
tectonic -k --keep-logs presentation/presentation.tex
python scripts/validate_project.py --check-links
```

The rebuilt PDF passes 12-page, 16:9, nonblank-text, physical text-boundary,
title-information, author-metadata, and required-public-link checks. Every
external PDF annotation must use HTTPS and pass an actual GET request; local
file actions are rejected. The 12 speaker-note sections still total 600 seconds.
The slides retain TL;DR, literature review, methodology, mathematical derivations,
results, and a clickable project source link. Existing numerical artifacts and
trained models are reused unchanged. Historical reproducibility evidence is
retained in the validation JSON and explicitly marked as not rerun during this
submission preparation. The supplementary external-link limitation above remains
documented. No distribution license has been selected on the owner's behalf.

Final visual review covered the 12-page contact sheet and full-size title,
GRPO-objective, and reference slides; no overlap, formula overflow, or truncation
was observed. Slides 2--9 and 11 have identical extracted text and rendered
pixels to the pre-submission PDF. Stored SHA-256 values for the original
numerical CSV, summary, slide macros, and verification report still match,
without rerunning experiments. Three in-memory negative checks confirmed that
the PDF validator rejects local source actions, missing public project source
links, and incorrect author metadata. All embedded PDF external URLs passed GET
checks; the supplementary technical note outside the PDF remains inaccessible.