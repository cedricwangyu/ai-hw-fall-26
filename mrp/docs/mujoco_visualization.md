# Small MuJoCo Visualization Supplement

This document describes only the original fixed-policy illustration. Actual
neural PPO/GRPO-style MuJoCo training is now available in the separate
[training experiment](mujoco_training.md) and [trained-policy viewer](../results/mujoco_training/index.html).

## Purpose

Connect same-context outcome comparisons to actual physical trajectories, without
adding RL training, a learned critic, or a PPO-versus-GRPO benchmark. The main
statistical evidence remains the analytically solvable categorical experiment.
The simulations are real Gymnasium 1.0.0 environments using MuJoCo 3.2.7.

Open the [local media viewer](../results/mujoco/index.html). It includes animated
GIF previews, downloadable GIF/MP4 media, diagnostic plots, and tables.
GIF previews work without a server; some embedded browsers restrict MP4 media
loaded from file-protocol pages. MP4 files were separately decoded and checked.
The [summary](../results/mujoco/summary.json) records actual versions, seeds,
returns, termination flags, score identities, media timing, and elapsed time.
The [validation](../results/mujoco/validation.json) records numerical reproduction
and actual simulator-pixel motion separately from changing text labels.

## Fixed experiment protocol

For each environment, collect exactly four trajectories. Reset with seed 2201
before each one, including simulator time and the TimeLimit wrapper. Compare
the full MuJoCo `mjSTATE_INTEGRATION` arrays to verify identical initial state.
For Reacher this also fixes the target. Resetting with different seeds would
change the context and would not satisfy this protocol.

Independent action RNG streams come from `SeedSequence(2201).spawn(4)` and are
separate from the reset RNG. Deterministic physics then gives conditionally
independent trajectories under the fixed policy. No parameters are fitted and
no seed search is performed. Seed 2201 is shared with the existing study.

Actions use a bounded, squashed Gaussian policy:

$$a_t=h\tanh(m(s_t)+\eta_t),\qquad \eta_t\sim N(0,\sigma^2 I).$$

Here $h$ is the native symmetric action limit. There is no post-sampling action
clipping. Both policies use engineered, fixed feedback, not a trained policy:

- **InvertedPendulum-v5:** $m=2\phi+0.3\dot\phi+0.1x+0.1\dot x$,
  $\sigma=0.32$, action limit 3, dt 0.04 s. The intentionally weak controller
  permits failures. The horizon is capped at 160 native steps (6.4 s), below
  the native 1000-step limit. Failure terminates immediately. In installed v5,
  the unhealthy terminal transition earns zero, so return can be steps minus 1.
- **Reacher-v5:** a two-link inverse-kinematics joint target with nominal lengths
  0.1 and 0.11 m, wrapped angular error $e$, and
  $m=0.35e-0.08\dot q$, $\sigma=0.12$, action limit 1, dt 0.02 s.
  Keep the native 50-step horizon (1 s). Use native distance/control rewards;
  neither reward shaping nor a success bonus is added.

The chosen constants are illustrative controller settings, not tuned RL
hyperparameters. Identical reset states do not imply identical trajectories:
each trajectory samples its own action noise. Policies differ between tasks;
there is no meaningful cross-task return comparison.

## From trajectories to group weights

Use the undiscounted native return $R_i=\sum_t r_{it}$. Reuse the main project's
`advantages` function for centered, LOO, and standardized weights. Standardization
uses ddof=0; exactly constant groups map to zero. A short horizon may yield all
equal Pendulum returns; that is a valid zero-signal group, not a failed run.
Reacher returns are all negative, but better-than-group-average returns receive
positive relative weights. A positive advantage is not evidence of task success.

For an interpretable score, consider an additive, state-independent latent mean
bias $b$: $m_b(s)=m(s)+b$. At $b=0$, the squashing Jacobian does not depend on $b$,
so the action score is $\eta_t/\sigma^2$ and the trajectory score is
$S_i=\sum_t\eta_{it}/\sigma^2$. Compute centered and LOO score estimates using
these full trajectory scores, without dividing by the episode length. The
sample identity $C_4=(3/4)U_4$ is checked numerically. It holds algebraically,
including variable stopping times; it is not an empirical test of unbiasedness.

Only one group per environment is visualized. We do not know the exact expected
physics gradient and do not claim mean bias, variance reduction, convergence,
learned improvement, PPO/GRPO equivalence, or a reproduction of original GRPO.
The policy score is for the bias family above, not for feedback gains.

## Media and reproduction

```sh
python -m pip install -r requirements-mujoco.txt
python -m experiments.visualize_mujoco --seed 2201 --horizon 160
python -m scripts.validate_mujoco
MRP_TEST_RENDER=1 python -m pytest -q
```

Use a working offscreen OpenGL backend. The tested macOS ARM64 environment uses
the native backend; other hosts may need EGL or OSMesa configuration. No GPU
training is needed. The optional FFmpeg wheel is used only for MP4 encoding.
Base-only installs can run the numerical study without these dependencies;
optional tests skip when the physics packages are unavailable.

Each trajectory has an NPZ with observations, actions, rewards, times, full
initial state, positions, and trajectory score. CSV tables contain all three
weights. MP4 and GIF synchronize trajectories by simulation time, including
the reset frame and final frame. Once an episode ends, hold its final image
and label it TERMINATED or TIME LIMIT; do not step again. Pendulum plays at 1x
and Reacher at 0.5x for visibility. GIF timing is quantized by the file format.
Final return/advantage labels refer to the full completed episode, not to an
online value estimate. Diagrams in the PDF use actual simulation stills.

Reproduction compares every saved numerical array against fresh no-render
rollouts, verifies every initial integration state, decodes MP4 frames, and
checks moving simulator pixels in all four GIF panels. Rendering is checked
separately because encoded video/GIF bytes are not asserted portable or identical.
Actual collection plus encoding was approximately 5.2 seconds on the tested Mac.

## Environment references

- [Gymnasium 1.0.0 InvertedPendulum](https://gymnasium.farama.org/v1.0.0/environments/mujoco/inverted_pendulum/)
- [Gymnasium 1.0.0 Reacher](https://gymnasium.farama.org/v1.0.0/environments/mujoco/reacher/)
- [MuJoCo computation and state](https://mujoco.readthedocs.io/en/3.2.7/computation/)

The installed environment implementation controls reward semantics; current
unversioned website defaults may differ. These environments supply physics,
assets, and native rewards. The surrounding group-weight visualization is this
project's educational supplement.