# Actual MuJoCo Training Results

3 training seeds per algorithm/environment; 65536 actual environment transitions per run.

No hand-coded feedback or inverse kinematics initializes the trained policies. Both start with identical random neural actors.
PPO is Stable-Baselines3 with a learned critic and GAE; grouped is a critic-free continuous-control GRPO-style adaptation.
Native rewards; Pendulum is explicitly capped at 200 steps, Reacher at its native 50 steps.

| Environment | Method | Initial held-out return | Final held-out return | SD across training seeds |
| --- | --- | ---: | ---: | ---: |
| InvertedPendulum-v5 | PPO (SB3, learned critic) | 23.000 | 200.000 | 0.000 |
| InvertedPendulum-v5 | GRPO-style (grouped outcomes, no critic) | 23.000 | 198.733 | 2.194 |
| Reacher-v5 | PPO (SB3, learned critic) | -12.838 | -9.758 | 0.227 |
| Reacher-v5 | GRPO-style (grouped outcomes, no critic) | -12.838 | -9.998 | 0.199 |

## Evaluation and limitations

Twenty held-out initial-state/target seeds are evaluated deterministically for every trained model, before and after training.
The learning curve uses five separate development reset seeds. No best-checkpoint or best-training-seed selection is used.
Thin curves are individual training seeds; shaded bands are +/- one training-seed SD, not confidence intervals.
Grouped evaluations occur after complete update batches, so their actual checkpoint transition counts differ slightly; thick curve x values are mean actual budgets for the corresponding evaluation ordinal, not interpolated runs.
GRPO-style gives one standardized native episode-return weight to every action and averages within each trajectory before across trajectories. This length-weighted surrogate is not raw-return REINFORCE.
It uses same-full-initial-state groups with independent Gaussian action sampling, clipped ratios, beta=0 (no reference KL), and no critic. It is not original token-level GRPO.
PPO and grouped policies share initial actors, architectures, native action bounds, and interaction budgets, but not identical optimizer work, objectives, or hyperparameters.
The policy samples Gaussian latent actions; only executed actions are clipped. Likelihoods use stored pre-clipping actions, matching SB3 semantics.
Incomplete final groups count against the budget but are not used as complete-return training examples. Their counts are in grouped_updates.csv.
Models are final checkpoints. Before/after media use the first declared training seed and held-out reset seed 90000. Failed episodes hold their final frame, not additional simulated steps.
Three training seeds are a small educational comparison, not a statistically decisive benchmark or universal method ranking.

## Files

[Local trained-policy viewer](index.html), [learning curves](learning_curves.png), [all evaluations](evaluations.csv), [summary and versions](summary.json).
