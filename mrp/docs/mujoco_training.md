# Actual MuJoCo Policy Training

## Scope and artifacts

This experiment actually trains neural policies through MuJoCo interaction on
InvertedPendulum-v5 and Reacher-v5. It is separate from the original fixed-policy
visualization and from the analytic bandit study. The learned policies are not
hand-engineered feedback controllers, bandit logits, or replayed demonstration
actions. The implementation uses PyTorch 2.6.0 and Stable-Baselines3 2.4.1.

- [Trained-policy viewer](../results/mujoco_training/index.html): real initial
  versus final-policy GIFs, MP4s, learning curves, and evaluation summary.
- [Generated report](../results/mujoco_training/report.md) and
  [summary](../results/mujoco_training/summary.json): exact configuration/results.
- [All held-out evaluations](../results/mujoco_training/evaluations.csv) and
  [development curves](../results/mujoco_training/learning_curves.csv).
- [Validation evidence](../results/mujoco_training/validation.json): checkpoint
  reload, held-out replay, budget audit, pixel motion, and full retraining.
- [Trainer implementation](../src/mujoco_training.py) and
  [experiment runner](../experiments/train_mujoco.py).

## Training design

Run two methods on each task for three training seeds, 2201/2202/2203: twelve
completed runs. Each run consumes exactly 65,536 training environment transitions,
including any transitions discarded from an incomplete final grouped batch.
That is 786,432 training transitions in the whole experiment. Evaluation and
rendering transitions are separate and do not enter learning or that budget.

Use the native environment observations, action bounds, physics, and rewards.
InvertedPendulum has an explicit 200-step TimeLimit (8 simulated seconds), rather
than its native 1000-step limit. Reacher keeps the native 50-step TimeLimit
(1 simulated second). No reward shaping, success bonus, observation/reward
normalization, imitation warm-start, or hand-coded controller is used. A 200
Pendulum return therefore means surviving this capped episode, not solving
the native 1000-step problem. Terminations and truncations are handled explicitly.

Both policies have two hidden layers of 64 units and Tanh activations, a Gaussian
action mean output, and a learned state-independent log standard deviation,
initialized to -0.5. For each task/seed, copy the exact initialized PPO actor into
the grouped actor before either trains. Initial actor hashes and deterministic
outputs match. The grouped actor contains no value network. PPO has a separate
value network of the same hidden sizes. Both use CPU, one PyTorch thread, and
deterministic algorithms on the tested macOS ARM64 environment.

### Standard PPO baseline

Use Stable-Baselines3's established PPO implementation, not a new from-scratch
PPO core. It trains both the actor and critic, with:

| Parameter | Value |
| --- | ---: |
| Rollout transitions | 512 |
| Minibatch size | 64 |
| Maximum epochs per rollout | 5 |
| Adam learning rate | 0.0003 |
| Discount gamma | 0.99 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0 |
| Value coefficient | 0.5 |
| Gradient norm cap | 0.5 |
| Approximate old-policy target KL | 0.03 |

SB3 handles time-limit bootstrapping in its rollout buffer and performs its
usual approximate-KL early stop. Save complete initial and final SB3 models,
including policy/critic and optimizer state. Raw PPO update diagnostics are
saved in each run's `ppo_logs/progress.csv`.

### Critic-free continuous-control GRPO-style adaptation

This is explicitly an educational continuous-control adaptation, not original
token-level GRPO. Use SB3's tested independent Gaussian distribution for action
sampling and likelihoods, but a custom grouped outcome data collector/objective.

1. Draw a training-context reset seed. Reset the complete simulator and TimeLimit
   before each of four group members, using that same seed. Compare the full
   MuJoCo integration-state arrays, including time; this also fixes Reacher's
   target. Sample fresh independent action noise for each trajectory.
2. Freeze the rollout actor while collecting four such groups (16 complete
   trajectories) per optimizer batch. Training contexts vary between groups.
3. Use undiscounted native episode return for each trajectory. Compute group
   standardized advantages, ddof=0, no epsilon, constant groups mapped to zero.
4. Store every observed state, pre-clipping action, and old-policy log probability.
   Keep old log probabilities and outcome weights fixed throughout inner updates.
5. Optimize the PPO-style sign-sensitive clipped surrogate, epsilon 0.2, at
   every action using its trajectory's shared outcome advantage. Average across
   actions within each trajectory, then equally across trajectories:

$$L(\theta)=\frac1N\sum_{i=1}^{N}\frac1{T_i}\sum_{t=1}^{T_i}
\min\!\left(\rho_{it} A_i,\operatorname{clip}(\rho_{it},0.8,1.2)A_i\right).$$

Use Adam lr 0.0003, eps 0.00001, minibatches of 256 transitions, at most five
epochs, and gradient norm cap 0.5. Scale minibatch contributions to estimate
the same equal-trajectory-mass objective; do not silently make long trajectories
more important. Stop an update early if a minibatch's approximate old-policy KL
exceeds 0.045 (1.5 times 0.03). KL stopping is a heuristic, not a trust-region
guarantee. There is **no critic, GAE, reference-policy KL penalty, or entropy
bonus** in this adaptation. In particular beta=0; unlike the bandit clipped
suite, there is no fixed-reference regularization.

The action distribution is an unbounded latent Gaussian, matching SB3 PPO.
Only actions executed by MuJoCo are clipped to native bounds. Densities and
likelihood ratios use original pre-clipping Gaussian samples, not clipped
actions misinterpreted as Gaussian draws. This defines a valid latent-action
policy with deterministic clipping in the environment interface.

If the exact interaction budget ends mid-trajectory or mid-group, count all
consumed transitions but exclude that incomplete group from outcome training.
All complete groups preceding it can still be optimized. Record discarded
transition counts explicitly; used plus discarded transitions equals 65,536.
Episode logs record context seed, full initial-state hash, return, length,
advantage, and termination/truncation for every group member. Optimizer logs
record zero-advantage fractions, actor changes, KL, and ratio clipping.

## Evaluation protocol

Use five development reset seeds, 80000--80004, for periodic learning curves
roughly every 8192 training transitions. Grouped training evaluates only after
complete optimizer batches, so exact checkpoint positions vary slightly. Thin
curves show actual checkpoint coordinates for each training seed. Thick curves
show means with x equal to mean actual transitions at a shared evaluation
ordinal, with +/- one training-seed standard deviation. This is not interpolation
or a confidence interval. All actual coordinates are retained in the CSV.

Before and after training, evaluate deterministic mean actions on twenty
held-out reset seeds, 90000--90019, for every method/training seed. These are
not used for gradients, checkpoint selection, or learning-rate selection.
The reported final return is the mean over the twenty resets for each trained
model, then across three independently trained models. Report seed SD separately;
do not treat sixty episodes as sixty independent training runs. Validation
checks grouped training seeds do not overlap these development/test seed lists.

Use final models, not the best checkpoint. Initial/final animations always use
the first declared training seed 2201 and held-out reset seed 90000, even if a
particular episode does not improve. They contain real MuJoCo frames. Stopped
panels hold their final frame and explicitly label the episode end. Pendulum
plays at 1x and Reacher at 0.5x for visibility. GIF timing is format-quantized.

## Observed results and limits

| Task | Method | Initial mean | Final mean | Final training-seed SD |
| --- | --- | ---: | ---: | ---: |
| InvertedPendulum-v5 | PPO | 23.000 | 200.000 | 0.000 |
| InvertedPendulum-v5 | GRPO-style | 23.000 | 198.733 | 2.194 |
| Reacher-v5 | PPO | -12.838 | -9.758 | 0.227 |
| Reacher-v5 | GRPO-style | -12.838 | -9.998 | 0.199 |

Both methods actually learn and improve mean held-out reward. Pendulum reaches
or approaches the 200-step cap; this does not imply 1000-step or out-of-domain
stability. Reacher has modest average improvement and remains unsolved; target
distance and control cost both affect native return, so less negative reward
alone is not proof of successful reaching. Some individual held-out episodes
get worse. Learning curves can regress; no monotonic improvement is asserted.

Equal interaction budgets and actor initializations do not imply equal compute,
objective, variance, or hyperparameter tuning. PPO discounts and uses GAE and a
critic; the adaptation uses undiscounted outcomes, same-state repeated rollouts,
and equal-trajectory weighting. Their batch shapes and optimizer-step counts
differ. Three training seeds and two short tasks are insufficient for a general
method ranking, sample-efficiency claim, or a full PPO-versus-GRPO benchmark.
The exact fixed-context estimator proofs do not establish unbiasedness for this
length-averaged, clipped, changing-policy surrogate.

## Reproduce and inspect

```sh
python -m pip install -r requirements-mujoco-training.txt
python -m experiments.train_mujoco
python -m scripts.validate_mujoco_training --reproduce
MRP_TEST_RENDER=1 python -m pytest -q
```

The default twelve-run grid, evaluations, and media took about 94--100 seconds
in actual runs on this Mac, without GPU training. Timing is not a portable
performance claim. Full replay validation loaded all 24 initial/final models,
reproduced 480 stored held-out episode returns exactly, audited all 6456 complete
grouped training episodes, and checked actual motion in all media panels plus
MP4 decoding. A separate complete retraining reproduced all final actor tensors
exactly and evaluation/curve CSVs, report, and slide macros byte-for-byte.
Model archive bytes and wall times need not match; the learned tensors do.

Initial/final PPO checkpoints are named `ppo_initial.zip` and `ppo_final.zip`;
grouped checkpoints are `grouped_initial.pt` and `grouped_final.pt` in each task's
`seed_2201`, `seed_2202`, or `seed_2203` directory under the training result root.
These are real learned policy/optimizer artifacts, not plots alone.

## Library attribution

- [Stable-Baselines3 PPO documentation](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html)
- [Gymnasium InvertedPendulum](https://gymnasium.farama.org/v1.0.0/environments/mujoco/inverted_pendulum/)
- [Gymnasium Reacher](https://gymnasium.farama.org/v1.0.0/environments/mujoco/reacher/)

PPO core training, GAE, rollout handling, and Gaussian density utilities are
provided by Stable-Baselines3. MuJoCo/Gymnasium provide physics, observations,
assets, and native rewards. The grouped continuous-control adaptation and
experimental comparison are project code, not an official GRPO implementation.