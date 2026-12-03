# From PPO to GRPO

**[PDF Presentation: 12 slides, 10 minutes](https://github.com/cedricwangyu/ai-hw-fall-26/blob/main/mrp/presentation/presentation.pdf)**

Yu Wang | Sofia University | Artificial Intelligence | December 2026

**A Theoretical and Algorithmic Study** for a graduate Artificial Intelligence
Mini Research Problem. The project studies how group-based reward statistics can
replace a learned value baseline, and what changes statistically and computationally.
It is not a benchmark, an LLM fine-tuning project, or a full PPO/GRPO reproduction.

## Motivation and questions

TRPO and PPO address conservative policy updates. Their usual actor-critic
implementations also need advantage estimation. GRPO replaces learned value
prediction with within-question reward comparisons, removing a critic but
introducing sample-dependent centering and scaling.

1. Why does PPO clip its surrogate, and why is clipping not a TRPO KL constraint?
2. What variance reduction, bootstrapping, and credit assignment does a critic provide?
3. How does outcome-supervised GRPO use sequence rewards in token objectives?
4. What finite-sample bias follows from a self-including group mean?
5. What does random standardization change beyond this bias?
6. Which sampling, memory, and optimization trade-offs follow?

## Key theoretical results

For iid on-policy responses at a fixed context, scores $S_i$ with $\mathbb ES_i=0$,
parameter-independent rewards, and $g=\mathbb E[R_iS_i]$:

- Group centering has expectation $(G-1)g/G$ and equals $(G-1)/G$ times LOO
  **on every sample group**. LOO is unbiased for $G\ge2$.
- Writing $X=(R-\mu)S$, the exact LOO covariance is
  $\operatorname{Cov}(X)/G + [\operatorname{Var}(R)\mathbb E SS^\top+gg^\top]/[G(G-1)]$.
- Random group standardization preserves the centered direction within each
  nonconstant group, but can change the **expected** gradient direction.
- An exact three-action example has $g=(-0.46,-0.39,0.85)$ but standardized
  $G=2$ mean $(-0.16,-0.09,0.25)$, cosine $0.993649$.
- Binary rewards are a special case with preserved fixed-context expected
  direction and constant-group probability $q^G+(1-q)^G$.
- These are re-derivations and illustrative analyses, not claims of new algorithms
  or global properties of the clipped, token-weighted GRPO objective.

See [complete assumptions, proofs, and trade-offs](docs/theoretical_analysis.md).

## Results and presentation

- [PDF presentation](presentation/presentation.pdf): 12 widescreen Beamer slides.
- [LaTeX source](presentation/presentation.tex) and [600-second speaker notes](presentation/speaker_notes.md).
- [Actual numerical report](results/verification.md), [CSV with SEs and intervals](results/metrics.csv), [summary](results/summary.json).
- [Actual training results](results/training/report.md), [learning curves](results/training/learning_curves.png), and [training protocol](docs/training.md).
- [Actual MuJoCo training viewer](results/mujoco_training/index.html), [physical training results](results/mujoco_training/report.md), and [protocol](docs/mujoco_training.md).
- [Reference verification and attribution](docs/references.md).
- [Final validation record](docs/validation.md).

The default experiment uses 100,000 independent groups per configuration, seed
2201, $G\in\{2,4,8,16,32,64\}$, and three reward scenarios. For the multilevel
$G=2$ case, projection scale is approximately 0.5000 (SE 0.0016) for centering and
0.9999 (SE 0.0032) for LOO. Exact identities are checked independently by enumeration.
Intervals are pointwise, not simultaneous; MC bias norms are noisy plug-in diagnostics.

## Actual Policy Training

The project now includes real actor parameter updates, not just fixed-policy
gradient sampling. The [training implementation](src/training.py) has two suites:
unclipped estimator optimization and four-epoch clipped PPO-style/GRPO-style
optimization. PPO-style actually fits a scalar value baseline; GRPO-style uses
group-standardized rewards and no critic. Both clipped trainers use the same
exact KL penalty to a fixed reference policy.

```sh
python -m experiments.train_bandit
python -m scripts.validate_training --reproduce
```

The default study completed 1,540 training runs: twenty seeds, three reward
scenarios, group sizes 2/4/8, and a declared learning-rate sensitivity grid.
Each run uses 10,240 reward samples. Learning curves include across-seed
uncertainty, and all policy histories are retained. For multilevel G=4, mean
reward rises from 1.6667 to about 3.9884 (PPO-style) and 3.9755 (GRPO-style).
These are simplified bandit training results, not full-paper or MuJoCo training.
Estimator and clipped suites have different optimizer-step counts and objectives;
equal sampling budgets do not imply equal compute. See the [complete protocol](docs/training.md).

## Actual MuJoCo Training

Both InvertedPendulum and Reacher now have **actual neural policy training**,
not only fixed-policy videos. Open the [trained-policy viewer](results/mujoco_training/index.html)
for before/after animations and [learning curves](results/mujoco_training/learning_curves.png).

```sh
python -m pip install -r requirements-mujoco-training.txt
python -m experiments.train_mujoco
python -m scripts.validate_mujoco_training --reproduce
```

Twelve real runs compare established Stable-Baselines3 PPO (learned critic/GAE)
with a critic-free continuous-control GRPO-style adaptation. Each method uses
three training seeds and exactly 65,536 environment transitions per run, starting
from identical random neural actors. All initial/final models are saved. Native
rewards are unchanged; Pendulum is explicitly capped at 200 steps, Reacher at 50.

Held-out mean return changes from 23 to 200 (PPO) / 198.7 (GRPO-style) on
Pendulum, and from -12.84 to -9.76 / -10.00 on Reacher. Reacher improves modestly
and is not claimed solved. Twenty held-out resets are evaluated per model;
three training seeds are not a decisive algorithm benchmark. Full retraining
reproduced all final actor tensors. See [protocol and caveats](docs/mujoco_training.md).

## Fixed-policy MuJoCo Supplement

Open the [local simulation viewer](results/mujoco/index.html) for real
InvertedPendulum and Reacher videos, trajectory plots, and outcome weights.
Direct animations: [InvertedPendulum GIF](results/mujoco/inverted_pendulum/rollouts.gif)
and [Reacher GIF](results/mujoco/reacher/rollouts.gif).
The [simulation protocol](docs/mujoco_visualization.md) explains the policies,
trajectory score, assumptions, and limitations.

```sh
python -m pip install -r requirements-mujoco.txt
python -m experiments.visualize_mujoco
python -m scripts.validate_mujoco
MRP_TEST_RENDER=1 python -m pytest tests/test_mujoco_rollouts.py -q
```

This older supplement is **not the training experiment**: four independent trajectories per environment use
one fixed stochastic feedback policy and an identical initial simulator state.
The default seed 2201 yields Pendulum returns 160, 102, 160, 35, and Reacher
returns approximately -4.326, -4.685, -4.839, -4.440. These are one illustrative
group per task, not estimates of policy quality or PPO-versus-GRPO performance.
Media collection and encoding took approximately 5.2 seconds on the tested Mac;
this is an observed run time, not a portable performance guarantee.

## Base Installation

Python 3.9+ is required; the verified environment uses Python 3.9.6. No GPU or
PyTorch is needed because categorical scores and surrogate gradients are analytic.
PyMuPDF is used only for PDF inspection. Run from this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Top-level dependency versions are pinned. The tested base package set is
recorded in [requirements-lock.txt](requirements-lock.txt); its resolved wheels
were tested on macOS ARM64, not certified on every OS or Python version.
Optional physics/video dependencies are pinned separately in
[requirements-mujoco.txt](requirements-mujoco.txt); they are not in the base lock.
Actual MuJoCo training adds PyTorch and Stable-Baselines3 via
[requirements-mujoco-training.txt](requirements-mujoco-training.txt).

## Reproduction

```sh
python -m pytest -q
python -m experiments.verify_estimators --groups 100000 --seed 2201
python -m experiments.train_bandit
python -m scripts.validate_training --reproduce
tectonic -k presentation/presentation.tex
python scripts/validate_project.py --check-links
```

Install [Tectonic](https://tectonic-typesetting.github.io/) separately; on macOS,
`brew install tectonic` works. The first compilation downloads TeX resources.
The Python experiment uses only CPU and the local environment, without network.
Re-running the same seed reproduces the CSV and JSON on the tested environment;
PDF binary bytes can include timestamps. Alternative output directories are
supported via `--output /path/to/output`. The Beamer source reads default
`results/slide_metrics.tex` and figures, so regenerate the default results before
compiling the presentation. Do not mix a stale PDF with new experiment parameters.

The validator checks English/ASCII authored text, local links, a 12-page 16:9 PDF,
page text bounds, annotation targets, and required artifacts; it also renders a
contact sheet and page images. Visual inspection is still necessary to judge
legibility and overlap. Link-check failures can reflect blocking or connectivity.

## Implementation decisions and limits

[src/ppo.py](src/ppo.py) implements the maximization clipped surrogate and value-loss
helper. [src/training.py](src/training.py) supplies sampled bandit actor updates
and a learned scalar PPO-style critic, not temporal GAE training. [src/grpo.py](src/grpo.py)
implements a **one-token GRPO-style surrogate** with optional **exact categorical
forward KL**; the original sampled KL proxy is exposed separately for inspection.
Old policy, reward weights, and reference policy are frozen during differentiation.
Group standard deviation uses `ddof=0`, with no additive epsilon; exactly equal
groups map to zero. This explicit convention is not asserted as original-paper code.

The implementation is deliberately small. It does not test temporal credit
assignment, variable response length, real LLM memory, convergence, or model
quality. No universal variance, stability, or performance superiority is claimed.

## Repository structure

```text
src/                  Bandit, estimators, objectives, actual policy trainers
experiments/          Statistical checks, bandit/MuJoCo training, physics media
tests/                Enumeration, finite differences, invariance, edge cases
results/              Generated CSV, JSON, report, figures, validation artifacts
docs/                 Research plan, mathematical analysis, references, validation
presentation/         Beamer source, compiled PDF, timed English speaker notes
scripts/              Artifact, language, hyperlink, and PDF validation
```

## Source link and submission status

The project is publicly available on
[GitHub](https://github.com/cedricwangyu/ai-hw-fall-26/tree/main/mrp), including
[source code](src/) and the
[submission PDF](https://github.com/cedricwangyu/ai-hw-fall-26/blob/main/mrp/presentation/presentation.pdf).
The PDF links to this repository, the theoretical analysis, experiment results,
and MuJoCo media over HTTPS. The official DeepSeek-Math repository remains
clearly identified as upstream, not this project's source. The public source
link is configured in [source_link.tex](presentation/source_link.tex).
A distribution license has not been selected on the owner's behalf.

## References

Williams (1992), [REINFORCE](https://link.springer.com/article/10.1007/BF00992696);
Schulman et al. (2015), [TRPO](https://proceedings.mlr.press/v37/schulman15.html);
Schulman et al. (2016; preprint 2015), [GAE](https://arxiv.org/abs/1506.02438);
Schulman et al. (2017), [PPO](https://arxiv.org/abs/1707.06347);
Shao et al. (2024), [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300);
Ahmadian et al. (2024), [RLOO for RLHF](https://arxiv.org/abs/2402.14740).
Complete authors, version choices, equations used, and attribution are in
[references](docs/references.md).