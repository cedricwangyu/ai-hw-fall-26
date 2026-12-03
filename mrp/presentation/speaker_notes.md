# Speaker Notes

Total planned speaking time: **600 seconds (10 minutes)**, excluding questions.
All findings refer to the checked-in default experiment configuration. The public
project is available on [GitHub](https://github.com/cedricwangyu/ai-hw-fall-26/tree/main/mrp).
The official DeepSeek-Math repository is separately identified as upstream.

## Slide 1 - Title (20 seconds; 0:00--0:20)

This study asks what changes when group reward statistics replace the critic in
policy optimization. I focus on the mathematical transition from PPO to GRPO and
the statistical properties of the resulting estimators. There is no LLM training
or model leaderboard. The experiments are small, analytically tractable checks.

## Slide 2 - TL;DR (40 seconds; 0:20--1:00)

The motivation is that a learned prefix-value model can be expensive in language
model reinforcement learning. GRPO instead compares several answers to the same
question. The main analytical decision is to separate centering from dividing
by a random standard deviation. Centering alone shrinks the expected gradient
by one minus one over the group size. Leave-one-out corrects that shrinkage.
Standardization can additionally change the expected direction. The displayed
Monte Carlo numbers are actually generated results, with standard errors. The
direction counterexample is exact rather than a Monte Carlo artifact.

## Slide 3 - Research chain (40 seconds; 1:00--1:40)

The papers solve related but distinct problems. Williams supplies the score-function
estimator. TRPO motivates conservative policy updates, and PPO makes their practical
optimization simpler. GAE uses value predictions to reduce variance and handle
temporal credit. GRPO removes that learned value model in favor of within-question
comparisons. RLOO provides the natural statistical comparison for a sample-dependent
baseline. These arrows organize the argument, not publication chronology. The
question is not which acronym is best, but which parts of the gradient change
when we replace the advantage estimator.

## Slide 4 - Baseline invariance (40 seconds; 1:40--2:20)

Fix a context and assume iid on-policy responses, parameter-independent rewards,
common support, and sufficient regularity to differentiate an expectation. The
score has mean zero, and expected reward times score is the true gradient. A
baseline is harmless only when its product with that score has mean zero.
An action-independent baseline satisfies this property. A group mean containing
the action's own reward need not. This is the entire source of the finite-sample
correction, not an approximation error from a neural network. Even the true
mean is not necessarily the variance-optimal scalar baseline.

## Slide 5 - TRPO to PPO (55 seconds; 2:20--3:15)

TRPO optimizes an old-policy surrogate subject to an approximate average KL
constraint. The stronger theoretical guarantee and its practical approximation
must be distinguished. PPO instead clips the favorable improvement incentive
of a likelihood ratio. For a positive advantage, gains stop above the upper
threshold; for a negative advantage, they stop below the lower threshold.
This gives a pessimistic bound on the unclipped surrogate, not on actual return,
and does not force the learned policy into a KL ball. Separately, conventional
PPO uses a critic and GAE. Approximate bootstrapping can introduce bias, while
the complete-trajectory lambda-equals-one limit is return minus a baseline.
The value model adds inference, regression, optimizer state, and activations.

## Slide 6 - GRPO construction (60 seconds; 3:15--4:15)

The old policy samples several complete responses to one question. Their sequence
rewards are centered and standardized. Outcome-supervised GRPO assigns the same
normalized outcome advantage to every token in each response. The optimization
still uses token-level ratios and averages over tokens within each response.
That length factor matters: this is not automatically an unbiased estimator of
the unweighted sequence-return gradient. Keep three policies separate. Old
generates the batch and supplies the frozen denominator; current is optimized;
reference is a regularization anchor. DeepSeekMath uses a nonnegative sampled KL
proxy. Its value has the forward-KL expectation under current-policy sampling,
not generally under stale old-policy samples. Our one-token implementation uses
exact categorical KL to avoid confusing these distinctions with baseline effects.

## Slide 7 - Finite-sample statistics (75 seconds; 4:15--5:30)

Here is the key calculation. Multiply the group mean by the score of response i.
The own-reward term contributes g divided by G. Every other response contributes
zero by independence and the zero-mean score identity. Subtracting the group
mean therefore leaves one minus one over G times the gradient. With leave-one-out,
the baseline is independent of the current pair, giving unbiasedness. More
strongly, centered and leave-one-out estimators differ by the same scalar on
every realized group. Their variances consequently differ by its square. The
bottom formula is an exact covariance expression obtained by viewing LOO as an
order-two U-statistic. The second positive semidefinite term quantifies the cost
of estimating the baseline from other samples instead of knowing the true mean.
Unbiasedness does not guarantee minimum variance or minimum MSE.

## Slide 8 - Normalization (70 seconds; 5:30--6:40)

Within one nonconstant group, dividing by a positive standard deviation preserves
the centered direction. But taking expectations mixes groups with different
random weights. The explicit three-action example shows noncollinear true and
standardized expected gradients at group size two. The cosine is close to one,
so this is not a claim of catastrophic rotation, only a rigorous counterexample
to universal direction preservation. At a fixed context and large group size,
the update converges to g divided by the reward standard deviation. Across
contexts, those scales reweight questions. This is generally not the gradient
of raw expected reward or of expected standardized reward. Binary outcomes are
a useful special case: their expected direction is preserved, but all-success
and all-failure groups provide no relative reward signal. Their total probability
is the displayed binomial expression.

## Slide 9 - Numerical checks and actual training (65 seconds; 6:40--7:45)

First, fixed-policy Monte Carlo and exact enumeration verify the theoretical
scaling identities. Then I actually train the categorical actor from uniform
probabilities, using only sampled rewards for updates. The full grid contains
1,540 runs with twenty seeds per setting and 10,240 reward samples per run.
The plot shows exact expected reward, with pointwise across-seed intervals.
Uncorrected centering learns more slowly here; compensating its learning rate
makes its entire path match LOO. I also run the clipped objectives for four
epochs per batch. PPO-style learns a scalar value baseline, while GRPO-style
has no critic. Both improve reward substantially. These clipped curves cannot
be directly ranked against the one-step estimators: they use more optimizer
steps and a KL penalty. Binary and multilevel outcomes also give different
relative rankings. This is actual simplified policy training, not a complete
PPO or GRPO reproduction, and not a universal sample-efficiency result.

## Slide 10 - Actual MuJoCo training (55 seconds; 7:45--8:40)

Here both methods really train neural policies through MuJoCo interaction.
The baseline is Stable-Baselines3 PPO with GAE and a learned critic. The other
method is a continuous-control GRPO-style adaptation: same-state trajectory
groups, standardized native episode returns, clipped action ratios, no critic,
and no reference KL penalty. This is not original token-level GRPO. Each task
uses three training seeds, identical initial actors, and 65,536 interactions
per run. Twenty held-out reset seeds evaluate each initial and final model.
Pendulum reaches or approaches our explicit 200-step cap. Reacher improves only
modestly and is not solved. Shading is training-seed standard deviation, not a
confidence interval. All final models are saved and the linked viewer shows
actual before/after physics. Independent full retraining reproduced their actor
tensors. Equal interaction budgets do not mean equal optimizer work or identical
objectives, so these small experiments establish learning, not a universal ranking.

## Slide 11 - Conclusions and limitations (45 seconds; 8:40--9:25)

There are three takeaways. First, conservative updates and advantage estimation
are separate design choices. Second, same-group centering has a simple exact
finite-sample shrinkage, and LOO fixes it with a quantifiable variance cost.
Third, random standardization is a more substantive distribution-dependent
weighting operation. The scope restriction is crucial: these proofs concern
iid on-policy score estimates at a fixed context without clipping. They do not
prove convergence or global properties of the complete GRPO objective. Natural
extensions include context weighting, variable response lengths, and dependent
response sampling. The established algorithms and baseline ideas are credited
to their original sources; no novelty is claimed.

## Slide 12 - References and source (35 seconds; 9:25--10:00)

These are clickable primary references. The accompanying repository contains
full derivations, a modular NumPy implementation, exact and numerical tests,
generated figures, and reproduction commands. The PDF links to public GitHub
source, full theoretical analysis, experiment results, and MuJoCo media.
The upstream DeepSeek repository is explicitly labeled upstream,
not misrepresented as this study's code. The central answer is that removing a critic trades learned value
prediction for group sampling and changes the statistical estimator.