# Actual Policy Training Protocol

## Research question and scope

The fixed-policy estimator study establishes local statistical identities. This
extension asks what happens when sampled gradients actually update a policy.
It adds real training, not another sampling-only evaluation. Both the actor
parameters and the PPO-style scalar critic are learned from sampled data.

This remains a controlled, one-context, three-action categorical experiment,
not an LLM reproduction or a temporal continuous-control benchmark. This document
covers bandit training only. Actual MuJoCo PPO and GRPO-style policy learning is
now a separate completed experiment; see the [MuJoCo training protocol](mujoco_training.md).
The original fixed-policy MuJoCo animations are retained separately, not labelled
as learned-policy evidence.

## Two complementary training suites

### Unclipped estimator optimization

For each fresh on-policy batch, partition 64 responses into groups of size G,
compute each group's existing score estimate, average across groups, and update

$$\theta_{k+1}=\theta_k+\alpha\widehat g_k.$$

There is one gradient-ascent step per batch, no momentum, no gradient clipping,
no entropy bonus, and no KL penalty. Compare REINFORCE, centered, LOO,
standardized, and centered with compensated learning rate $\alpha G/(G-1)$.
Exact gradients are never used to update parameters.

Since $C_G=(G-1)U_G/G$ on every group, compensated centered and LOO have the same
updates in exact arithmetic when their policies and sampled batches agree.
With paired RNG streams and plain ascent they therefore have matching paths.
Across the observed full grid their largest floating-point logit difference
was $8.88\times10^{-16}$. Finite-precision RNG threshold effects can in general
break exact path coupling; this result is not claimed for arbitrary optimizers,
gradient clipping, different samples, or separate hyperparameter schedules.

### Clipped surrogate optimization

Implement two trainers using the existing analytic objective gradients:

1. **PPO-style actor/critic:** the value model is a trainable scalar $v$ for the
   single context, initialized to zero. Sample a batch under the old actor and
   freeze $A_i=R_i-v_{old}$. Take four actor gradient-ascent epochs on the frozen
   batch and old policy. Then fit the value with one MSE step:
   $v\leftarrow v+2\alpha_V(\bar R-v)$, $\alpha_V=0.1$.
2. **GRPO-style actor:** use group-standardized outcomes, ddof=0, with equal
   groups mapped to zero. Take four actor epochs on the same frozen old-policy
   batch. No critic exists and no value loss is optimized.

Both use clip epsilon 0.2 and subtract beta=0.02 times exact forward categorical
KL to the initial uniform policy. Reference logits never change. Old logits are
copied once per rollout batch, not once per inner epoch. Rewards and advantage
weights never change during those epochs. No additional reward calls occur
during inner optimization. The scalar PPO critic is fitted after computing the
batch's fixed advantages, so its same-batch fit cannot leak into those weights.
For terminal one-step episodes, the return target is simply R; no temporal GAE,
discount bootstrapping, value clipping, or shared actor/critic backbone is used.

The two clipped methods do not necessarily optimize the same raw-reward
objective: group normalization alters the update field and its effective scale
relative to KL. Equal beta is a controlled setting, not proof of equal effective
regularization. The exact KL is a documented simplification of original GRPO.
These are PPO-style and GRPO-style training, not complete paper reproductions.

## Declared experiment grid

- Start every actor at logits [0, 0, 0], hence a uniform categorical policy.
- Twenty seeds: 2201 through 2220; do not select a best seed or checkpoint.
- Three reward scenarios: means [0, 1, 4], those means with independent Gaussian
  reward noise std 0.7, and binary means [0, 0, 1].
- Main grid: group sizes 2, 4, 8 and base learning rate 0.1 for all scenarios.
- Sensitivity grid: additionally test base rates 0.05 and 0.2 for multilevel G=4.
- Each run collects 64 rewards per iteration for 160 iterations: 10,240 reward
  samples. All groups fit exactly in a batch; no partial groups are discarded.
- Seven algorithm settings, eleven environment/group/rate configurations,
  twenty seeds: 1,540 completed training runs.

The configuration is deliberately small and fully reported, not optimized from
test results. Same-seed methods start from paired RNG streams, not identical
realized batches after their policies diverge. Seeds are reused across settings,
so cross-method differences are paired, not independent samples. Within each
method the twenty seeds are independent replicates.

Reward samples are matched across all methods. Optimizer work is matched within
each suite, not across suites: the estimator suite takes 160 actor steps; the
clipped suite takes 640 plus critic steps for PPO-style. The clipped suite also
has KL regularization. A larger final reward in the clipped row is not isolated
evidence for the value model, clipping, or lower total compute.

## Evaluation and recorded artifacts

Evaluate exact expected reward, $p_\theta^\top r$, and exact probability of an
optimal action at initialization and after every update. These oracle quantities
are evaluation-only and consume no extra sampled reward or optimization input.
No noisy evaluation rollouts or best-checkpoint selection are needed.

The [learning curves](../results/training/learning_curves.png) show twenty-seed
means with pointwise normal bands mean +/- 1.96 sample SE. They are descriptive,
not simultaneous confidence bands or statistical tests for every point. Narrow
bands in this tiny problem are possible and are not hidden smoothing; every
iteration is plotted with no smoothing or interpolation-based resampling.

- [runs.csv](../results/training/runs.csv): each seed's final reward, final policy,
  sample and actor-step counts, normalized curve area, and threshold crossing.
- [curves.csv](../results/training/curves.csv): each update's mean, SE, and interval.
- [trajectories.npz](../results/training/trajectories.npz): every seed's entire
  logit/reward/optimal-probability path and constant-group fractions. Clipped
  trainers also record exact reference and old-policy KL, reward-surrogate
  clipped fraction, scalar values, and pre-fit critic MSE. Zero-valued GRPO
  value fields mean not applicable, not a fitted zero critic.
- [sensitivity](../results/training/sensitivity.png): group-size and base-rate
  sensitivity for the estimators. Clipped sensitivity records are also in the
  complete CSV/NPZ outputs, not silently discarded.
- [training diagnostics](../results/training/training_diagnostics.png): actor
  reference KL, clipped fraction, and PPO critic learning for multilevel G=4.
- [summary](../results/training/summary.json), [results report](../results/training/report.md),
  and [validation](../results/training/validation.json): all configurations and
  independent reproduction evidence. Only [runtime](../results/training/runtime.json)
  is intentionally nondeterministic.

Normalized curve area is the trapezoidal area of exact expected reward against
sample budget divided by that budget, not realized online return or cumulative
regret. The 90%-gap threshold is initial value plus 0.9 times the gap to maximal
mean reward. First crossing is not sustained success. Non-reached runs remain
explicitly marked; their sample counts are not imputed as successes.

## Observed results and interpretation

For multilevel G=4 and base rate 0.1, initial expected reward is 1.6667. Final
twenty-seed means are approximately 3.9528 for LOO, 3.9348 for uncorrected
centered, and 3.8917 for standardized. Compensated centered matches LOO.
The clipped trainers reach approximately 3.9884 (PPO-style) and 3.9755
(GRPO-style), with a maximum mean reward of 4. In binary rewards GRPO-style
instead reaches about 0.9930 versus 0.9872 for PPO-style. Full SEs and all
settings are in the generated report; these observations are not a ranking
that generalizes beyond these reward distributions and step sizes.

Standardized updates are slower on the multilevel example yet faster on the
binary example at the same numerical step size. Normalization changes scale
and group weighting, not just finite-sample bias. A training-speed difference
under one common learning rate does not establish superior sample efficiency
after method-specific tuning. The declared rate sweep is a small sensitivity
check, not exhaustive tuning or a separate held-out benchmark.

The PPO-style critic visibly learns from zero toward the actor's current value.
The GRPO-style clipped fraction is zero in the displayed default setting: its
small updates never activate the clipped branch there. The implementation and
objective tests cover clipping, but these curves do not demonstrate a benefit
from clipping. Reference KL can grow toward the deterministic-policy limit
log(3); clipping is not a global KL guarantee.

## Reproduce

```sh
python -m experiments.train_bandit
python -m pytest tests/test_training.py -q
python -m scripts.validate_training --reproduce
```

The full training grid took about 28.5 seconds on the tested macOS ARM64 machine,
using the base NumPy/Matplotlib environment with no GPU or PyTorch. This is an
observed end-to-end time, not a portable speed claim. A full rerun reproduced
all raw arrays exactly and deterministic CSV, JSON, report, and slide macros
byte-for-byte. Plot/PDF/NPZ container byte identity is not required because
metadata/encoding can differ; raw numerical contents are compared directly.