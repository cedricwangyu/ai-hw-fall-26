# Actual Policy Training Results

1540 completed runs; 20 seeds per setting; 10240 reward samples per run.

All policies start uniform. Exact expected reward is evaluated without extra samples or oracle-gradient updates.
Intervals in plots are pointwise normal mean +/- 1.96 seed SE, not simultaneous confidence bands.

## Main results (G=4, base learning rate 0.1)

| Scenario | Method | Initial reward | Final reward (mean +/- SE) | Mean curve reward |
| --- | --- | ---: | ---: | ---: |
| multilevel | REINFORCE | 1.6667 | 3.9528 +/- 0.0001 | 3.7134 |
| multilevel | Centered | 1.6667 | 3.9348 +/- 0.0008 | 3.6330 |
| multilevel | LOO | 1.6667 | 3.9528 +/- 0.0007 | 3.7105 |
| multilevel | Standardized | 1.6667 | 3.8917 +/- 0.0009 | 3.4657 |
| multilevel | Centered (LR compensated) | 1.6667 | 3.9528 +/- 0.0007 | 3.7105 |
| multilevel | PPO-style + fitted value | 1.6667 | 3.9884 +/- 0.0004 | 3.9029 |
| multilevel | GRPO-style (no critic) | 1.6667 | 3.9755 +/- 0.0004 | 3.8281 |
| noisy | REINFORCE | 1.6667 | 3.9532 +/- 0.0002 | 3.7136 |
| noisy | Centered | 1.6667 | 3.9339 +/- 0.0006 | 3.6368 |
| noisy | LOO | 1.6667 | 3.9523 +/- 0.0007 | 3.7147 |
| noisy | Standardized | 1.6667 | 3.8820 +/- 0.0008 | 3.4447 |
| noisy | Centered (LR compensated) | 1.6667 | 3.9523 +/- 0.0007 | 3.7147 |
| noisy | PPO-style + fitted value | 1.6667 | 3.9885 +/- 0.0004 | 3.9035 |
| noisy | GRPO-style (no critic) | 1.6667 | 3.9747 +/- 0.0005 | 3.8202 |
| binary | REINFORCE | 0.3333 | 0.9405 +/- 0.0001 | 0.7769 |
| binary | Centered | 0.3333 | 0.9140 +/- 0.0005 | 0.7258 |
| binary | LOO | 0.3333 | 0.9404 +/- 0.0003 | 0.7763 |
| binary | Standardized | 0.3333 | 0.9688 +/- 0.0003 | 0.8468 |
| binary | Centered (LR compensated) | 0.3333 | 0.9404 +/- 0.0003 | 0.7763 |
| binary | PPO-style + fitted value | 0.3333 | 0.9872 +/- 0.0002 | 0.9236 |
| binary | GRPO-style (no critic) | 0.3333 | 0.9930 +/- 0.0001 | 0.9507 |

## Interpretation and boundaries

Compensated centered and LOO training agree to maximum logit error 8.88e-16 across the grid.
This is a pathwise consequence of the estimator identity with plain gradient ascent and paired RNG streams, not a new convergence theorem.
The learning-rate sweep (0.05, 0.1, 0.2) and group-size sweep (2, 4, 8) are reported without selecting a winner.
Unclipped estimators use one actor step per batch and no KL penalty. The clipped suite uses four actor steps and beta=0.02 for both trainers.
Compare within suites: equal reward budgets do not imply equal optimizer work or identical objectives.
PPO-style fits a scalar one-state critic; no temporal GAE is needed for terminal one-step episodes. GRPO-style has no critic.
The exact categorical KL replaces the original sampled proxy. No LLM, MuJoCo learning, universal ranking, or convergence claim is made.
The displayed mean curve reward is trapezoidal area divided by the sample budget, not realized online return or cumulative regret.
Steps-to-threshold is first crossing, not sustained success. Non-reached runs remain labelled not_reached.

## Artifacts

[Learning curves](learning_curves.png), [sensitivity](sensitivity.png), [critic/KL diagnostics](training_diagnostics.png).
[Per-seed metrics](runs.csv), [curve means and SEs](curves.csv), [all final metrics](final_metrics.csv), [protocol metadata](summary.json).
