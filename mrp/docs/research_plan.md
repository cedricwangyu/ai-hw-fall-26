# Research Plan

## Scope and evidence

Study the progression REINFORCE -> TRPO -> PPO -> outcome-supervised GRPO.
The statistical target is the fixed-context, on-policy, unclipped score-function
gradient, not a global characterization of the complete GRPO algorithm.
All implementations are CPU-only illustrations, not original-paper replications.

## Questions and notation

Let responses/actions be iid from pi_theta(.|x), rewards R_i, scores
S_i = grad_theta log pi_theta(A_i|x), group size G, and g = E[R S].
Assume parameter-independent rewards, common support, interchangeability of
expectation and differentiation, and the moments needed by each result.

1. How does TRPO motivate PPO's clipped surrogate without guaranteeing a trust region?
2. Which variance reduction and temporal credit assignment does a critic provide?
3. What changes when same-context group statistics replace that critic?
4. Does self-inclusion yield E[g_centered] = (G-1)g/G?
5. Does leave-one-out remove this bias, and how does normalization change direction?
6. Which computational benefits require additional sampling or sacrifice credit assignment?

## Stages and discriminating checks

1. Verify original references and equations; distinguish publication and preprint years.
2. Derive baseline results, an exact variance identity, binary-reward behavior,
   and a finite-support counterexample for standardized gradient direction.
3. Implement the categorical bandit and estimators; enumerate small groups to
   falsify the scaling hypothesis and check gradients by finite differences.
4. Run seeded Monte Carlo experiments with component standard errors; compare
   bias, covariance trace, MSE, magnitude, direction, and constant-reward groups.
5. Write derivations, source provenance, reproduction instructions, and limitations.
6. Only after results exist, write TL;DR, a 12-slide Beamer PDF, and 600-second notes.
7. Rerun tests and experiments; inspect PDF bounds, rendered pages, links, and language.

## Deliberate boundaries

No LLM fine-tuning, GPU, performance leaderboard, or claim of novel algorithms.
Use population-divisor within-group standard deviation (ddof=0), explicitly
distinguishing it from ddof=1 and from unspecified conventions in the paper.
Set standardized advantages to zero for exactly constant groups.
Keep old/current/reference policies distinct; use exact categorical forward KL
in the illustrative objective, and document the original sampled KL separately.
The completed project is published at the owner's public
[GitHub repository](https://github.com/cedricwangyu/ai-hw-fall-26/tree/main/mrp).
Submission preparation updates public links and author information only;
existing experiments, mathematical derivations, and conclusions are retained.

## Optional physical illustration

At the owner's request, add InvertedPendulum-v5 and Reacher-v5 with four
independently sampled trajectories from an identical seeded state per task.
Use fixed stochastic feedback policies, no training or quality comparison.
Render real MuJoCo frames and reuse the existing outcome-weight functions.
The discriminating checks are complete initial-state equality, independent
reproducible action streams, finite bounded actions, the sample centered/LOO
identity, and actual motion in decoded media. The bandit remains the only
experiment with an exact expected-gradient reference. See the
[simulation protocol](mujoco_visualization.md).

## Actual optimization extension

The owner requested training in addition to fixed-policy checks. Train the
categorical actor using sampled estimators and separately run frozen-batch
PPO-style actor/critic and GRPO-style actor-only optimization. Use twenty seeds,
equal reward-sample budgets, three reward distributions, group sizes 2/4/8,
and a declared learning-rate sensitivity grid. Evaluate exact expected reward
without putting oracle gradients into updates. Test a manual single update,
frozen-old-policy multi-epoch behavior, critic learning, seed reproduction, and
compensated-centered/LOO path equivalence. Retain all runs and report uncertainty,
not a selected best seed. The [training protocol](training.md) documents the
one-step simplifications and distinguishes training from untrained MuJoCo media.

## Actual MuJoCo learning extension

The owner clarified that physical-environment training is required, not just
bandit learning. Train established SB3 PPO and a clearly labelled continuous-control
GRPO-style grouped-outcome actor on InvertedPendulum and Reacher. Use identical
initial neural actors per seed, three training seeds, native rewards, and exact
matched interaction budgets. Save actual initial/final models and optimizer
states. Evaluate final policies on held-out reset/target seeds, preserving weak
or regressing results, and show true before/after physics. Check actor/critic
changes, full-state grouping, frozen old log probabilities, exact budget counts,
checkpoint reload, independent evaluation replay, and full retraining. The
[physical training protocol](mujoco_training.md) records the completed experiment
and limitations; the old no-training supplement is no longer the main evidence.