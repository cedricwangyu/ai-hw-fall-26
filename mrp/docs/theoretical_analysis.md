# From PPO to GRPO: Theoretical and Statistical Analysis

## 1. Scope, provenance, and notation

This is a theoretical mini research study with illustrative CPU implementations,
not an LLM training study or a reproduction of DeepSeekMath. Numbered results
below are re-derived here, not claimed as novel. REINFORCE, TRPO, GAE, PPO,
GRPO, and RLOO are established methods; see [references](references.md).

The logical question is: after making policy updates conservative, can we remove
the learned critic, and what statistical price does the replacement pay?

Fix a context $x$. Sample $(A_i,R_i)_{i=1}^G$ iid under $\pi_\theta(\cdot\mid x)$.
Let $S_i=\nabla_\theta\log\pi_\theta(A_i\mid x)$, $\mu=\mathbb E R$,
$g=\nabla_\theta\mu=\mathbb E[RS]$, and $\sigma^2=\operatorname{Var}(R)$.
An action can denote an entire response; its score then sums token scores.
The implementation instead uses single-step, single-token categorical actions.

Assume common parameter-independent support, differentiable policy, exchange of
derivative and expectation, and rewards/environment kernels with no explicit
parameter dependence. Assume $\mathbb E\|RS\|<\infty$ for means, and the
mixed second moments used below for covariance. Thus $\mathbb ES=0$.
For asymptotic expectation statements additional uniform-integrability conditions
are needed. The numerical bandit has finite support and optional independent
Gaussian reward noise, so all required polynomial moments exist.

Unless specified, baselines and reward weights are held fixed in differentiation.
These assumptions do not automatically hold for reused off-policy batches,
correlated or without-replacement response sampling, learned reward dependence,
clipping, or policy-dependent selection of groups.

## 2. Policy-gradient foundation

For a finite-horizon MDP, define
$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[\sum_{t=0}^{T-1}\gamma^t r_t\right],
\qquad Q^\pi_\gamma(s_t,a_t)=\mathbb E\left[\sum_{l=0}^{T-1-t}\gamma^l r_{t+l}\mid s_t,a_t\right].
$$
Time can be included in the state. Since environment probabilities do not depend
on $\theta$, $\nabla\log p_\theta(\tau)=\sum_t\nabla\log\pi_\theta(a_t\mid s_t)$.
The score-function identity and causality yield the policy gradient theorem form
$$
\nabla J=\mathbb E\left[\sum_t\gamma^t\nabla\log\pi_\theta(a_t\mid s_t)
Q^\pi_\gamma(s_t,a_t)\right].
$$
Replacing $Q$ by its sampled return gives REINFORCE. The outer $\gamma^t$ is
needed for this particular discounted objective; it is not silently discarded.
At $\gamma=1$, this is the finite episodic undiscounted formula.

For an action-independent $b(s)$,
$$
\mathbb E_{a\mid s}[b(s)\nabla\log\pi(a\mid s)]
=b(s)\nabla\sum_a\pi(a\mid s)=0.
$$
Hence $A^\pi=Q^\pi-V^\pi$ can replace $Q^\pi$. A deterministic or conditionally
independent baseline leaves the score estimator unbiased; using the current
sample to fit a baseline can invalidate that argument. Monte Carlo variance can
still be high. Minimizing covariance trace for a scalar constant baseline gives
$$
b^*=\frac{\mathbb E[R\|S\|^2]}{\mathbb E\|S\|^2},
$$
when the denominator is positive. Thus even the true mean reward is not in
general the variance-minimizing constant baseline. Bias, variance, and MSE refer
to the gradient estimator, not merely accuracy of the predicted reward.

## 3. TRPO to PPO: controlling updates is a different problem

With old-policy state distribution held fixed, the local surrogate uses
$\rho_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\rm old}(a_t\mid s_t)$:
$$
L(\theta)=\mathbb E_{s\sim d_{\rm old},a\sim\pi_{\rm old}}[\rho_t(\theta)A_{\rm old}(s,a)].
$$
Discounted occupancy weighting and a constant objective offset are suppressed.
The ratio corrects the conditional action distribution, not the state occupancy.
TRPO's practical update approximately maximizes $L$ subject to
$$
\mathbb E_{s\sim d_{\rm old}}D_{\rm KL}(\pi_{\rm old}(\cdot\mid s)\|\pi_\theta(\cdot\mid s))\le\delta.
$$
Its theoretical monotonic-improvement analysis uses a stronger worst-state
distributional control. Practical average-KL constraints and approximate
optimization already involve approximations. Fisher-vector products, conjugate
gradients, and line search make the update more involved than ordinary SGD.

PPO (2017), Eq. (7), replaces the constrained update with
$$
L^{\rm clip}=\mathbb E[\min\{\rho_t\widehat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\widehat A_t\}].
$$
Positive advantages stop earning extra surrogate gain above $1+\epsilon$;
negative advantages stop earning it below $1-\epsilon$. Harmful moves remain
penalized. This is a pointwise lower bound on the *unclipped surrogate*, not on
the actual return. PPO clipping neither enforces all ratios to remain in range
nor guarantees a KL trust region. It is not mathematically equivalent to TRPO.

The usual actor-critic implementation obtains advantages via GAE:
$$
\delta_t=r_t+\gamma V_\psi(s_{t+1})-V_\psi(s_t),\qquad
\widehat A_t^{\rm GAE}=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}.
$$
Use terminal masking and appropriate bootstrapping at truncated rollouts.
With complete trajectories, $\lambda=1$ telescopes to a Monte Carlo return minus
baseline and does not require an exact value function for baseline invariance.
For $\lambda<1$, approximate bootstrapping generally introduces bias; exact values
remove that source under the standard assumptions. Discounting relative to an
undiscounted target is a separate choice. GAE first appeared as a 2015 preprint
and at ICLR 2016; we cite it as Schulman et al. (2016).

A value loss is $L_V(\psi)=\mathbb E[(V_\psi(s_t)-\widehat V_t)^2]$.
The usual combined PPO objective maximizes $L^{\rm clip}-c_VL_V+c_H H(\pi)$.
The critic provides state/prefix-specific prediction and temporal credit
assignment, not just subtraction of a single group mean. PPO's clipped objective
can be used without a critic; a critic is a conventional advantage-estimation
component, not a logical prerequisite of the min/clip expression.

## 4. PPO to outcome-supervised GRPO

DeepSeekMath (2024), Sections 4.1.1--4.1.2 and Eqs. (3)--(4), samples $G$
responses $o_i$ to the same question from $\pi_{\rm old}$. A sequence-level reward
$R_i=r(x,o_i)$ gives $\widehat A_{i,t}=(R_i-\bar R)/s_G$ for every token $t$.
The source writes `std` without specifying a divisor; this project explicitly
uses $s_G^2=G^{-1}\sum_i(R_i-\bar R)^2$, not an assertion about its original code.

The paper's token-level surrogate is
$$
\mathbb E_{x,\{o_i\}\sim\pi_{\rm old}}\left[
\frac1G\sum_i\frac1{|o_i|}\sum_t
\left(\min\{\rho_{i,t}\widehat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\widehat A_i\}
-\beta\widehat k_{i,t}\right)\right],
$$
where $\rho_{i,t}=\pi_\theta(o_{i,t}\mid x,o_{i,<t})/
\pi_{\rm old}(o_{i,t}\mid x,o_{i,<t})$. Sequence reward, token ratio, and
per-response average of token objectives are distinct objects. The token ratio
is not a full sequence importance ratio. Moreover the factor $1/|o_i|$ means that,
even locally on-policy, the reward update need not equal the unweighted
sequence-return gradient analyzed in Section 5 when response lengths vary.

| Policy | Role | Differentiated during update? |
| --- | --- | --- |
| Current $\pi_\theta$ | Numerator and trainable policy | Yes |
| Old $\pi_{\rm old}$ | Response sampling and frozen denominator | No |
| Reference $\pi_{\rm ref}$ | Regularization anchor, often initial SFT | No |

The original iterative GRPO algorithm may refresh the reference between outer
iterations; it is fixed within the optimization being considered. Old and
reference are not interchangeable. No critic is required for these group
weights. Outcome supervision provides no separate learned prefix-value estimate;
the paper also discusses process supervision, outside our implementation scope.

With $z=\log\pi_{\rm ref}(a\mid h)-\log\pi_\theta(a\mid h)$, the paper uses
$\widehat k=e^z-z-1\ge0$. Assume current and reference have common support at
each fixed prefix and the required expectations are finite; support-truncating
decoding rules need separate treatment. At a fixed prefix $h$, under *current-policy* sampling,
$\mathbb E_{a\sim\pi_\theta}\widehat k=D_{\rm KL}(\pi_\theta\|\pi_{\rm ref})$.
Under old-policy samples this identity generally fails. Also a frozen-sample
derivative omits the derivative of the sampling law, so unbiasedness of the
value does not imply unbiasedness of its autodifferentiated gradient.
Our bandit implementation instead subtracts exact categorical forward KL, whose
value and gradient can both be computed exactly. This is a deliberate simplification.

## 5. Main statistical analysis

### Result 1: a sample-dependent baseline is not automatically invariant

Define the vanilla, centered, and leave-one-out estimators:
$$
V_G=\frac1G\sum_iR_iS_i,\quad
C_G=\frac1G\sum_i(R_i-\bar R)S_i,\quad
U_G=\frac1G\sum_i(R_i-\bar R_{-i})S_i,
\quad \bar R_{-i}=\frac1{G-1}\sum_{j\ne i}R_j.
$$
Here $G\ge2$ for LOO. For $j\ne i$, independence implies
$\mathbb E[R_jS_i]=\mu\mathbb ES_i=0$, whereas $\mathbb E[R_iS_i]=g$.
Consequently $\mathbb E[\bar R S_i]=g/G$ and
$$
\boxed{\mathbb EV_G=g,\qquad\mathbb EC_G=\frac{G-1}{G}g,\qquad\mathbb EU_G=g.}
$$
These are **expectation-level results**. The baseline containing $R_i$ is
action-dependent through that sample, invalidating naive baseline invariance.
The bias of $C_G$ is $-g/G$. It vanishes when $g=0$ or asymptotically.

The identity $R_i-\bar R_{-i}=G(R_i-\bar R)/(G-1)$ also gives the stronger
**sample-level identity**
$$\boxed{C_G=\frac{G-1}{G}U_G.}$$
Thus a scalar learning-rate adjustment corrects this particular unnormalized,
unclipped update. It does not repair stochastic standardization or all effects
of regularization and repeated clipped optimization. LOO predates this study;
RLOO for RLHF is discussed by Ahmadian et al. (2024), building on earlier work.

### Result 2: exact finite-sample covariance

Let $X=(R-\mu)S$, $\Sigma_X=\operatorname{Cov}(X)$, and $M=\mathbb E[SS^\top]$.
Then
$$
\boxed{\operatorname{Cov}(U_G)=\frac{\Sigma_X}{G}
+\frac{\sigma^2M+gg^\top}{G(G-1)}.}
$$
Proof: write $U_G$ as an order-two U-statistic with kernel
$h(Z_1,Z_2)=\tfrac12(R_1-R_2)(S_1-S_2)$. Its Hoeffding projections are
$$
h_1(Z_1)=\tfrac12(X_1-g),\qquad
h_2(Z_1,Z_2)=-\tfrac12[(R_1-\mu)S_2+(R_2-\mu)S_1].
$$
They are orthogonal with $\operatorname{Cov}(h_1)=\Sigma_X/4$ and
$\operatorname{Cov}(h_2)=(\sigma^2M+gg^\top)/2$; the U-statistic variance
decomposition $4\operatorname{Cov}(h_1)/G+
2\operatorname{Cov}(h_2)/[G(G-1)]$ proves the formula.
LOO summands are dependent; treating them as independent is incorrect.

Moreover,
$$
\operatorname{Cov}(V_G)=\operatorname{Cov}(RS)/G,\qquad
\operatorname{Cov}(C_G)=((G-1)/G)^2\operatorname{Cov}(U_G).
$$
LOO exceeds the oracle-mean baseline variance $\Sigma_X/G$ by a positive
semidefinite term. It need not improve on vanilla REINFORCE for every problem.
For Euclidean risk, $\operatorname{MSE}(C_G)=
\operatorname{tr}\operatorname{Cov}(C_G)+\|g\|^2/G^2$;
$\operatorname{MSE}(U_G)=\operatorname{tr}\operatorname{Cov}(U_G)$.
No universal finite-$G$ MSE ranking follows. With total response budget $B$,
averaging $B/G$ independent groups gives covariance $G\operatorname{Cov}(\widehat g_G)/B$,
assuming divisibility. Group-size plots with fixed number of groups use different
response budgets; the CSV therefore also reports the budget-adjusted variance.

### Result 3: random standardization is not only the finite-sample correction

Set $T_G=C_G/s_G$ for $s_G>0$ and zero otherwise. On each nonconstant group,
standardization preserves $C_G$'s direction, but across groups the random
denominator correlates with the numerator. In general
$\mathbb E[C_G/s_G]\ne\mathbb EC_G/\mathbb Es_G$, and no universal scalar
multiple of $g$ describes the expectation.

For a strict finite-support counterexample, take logits with probabilities
$p=(0.2,0.3,0.5)$ and rewards $(0,1,4)$. Here $S(a)=e_a-p$,
$\mu=2.3$, and $g=(-0.46,-0.39,0.85)$. At $G=2$,
$$
T_2=\tfrac12\operatorname{sgn}(R_1-R_2)(S_1-S_2),\qquad
\mathbb ET_2=(-0.16,-0.09,0.25).
$$
The second expression follows by summing the three unordered distinct pairs
with weights $p_ap_b$. The vectors are not collinear (cosine approximately
0.993649). This exact result is checked by ordered-group enumeration and Monte
Carlo; the decimals in the input are defining constants, not fitted observations.

For $\sigma>0$, laws of large numbers imply the **asymptotic result**
$T_G\to g/\sigma$ almost surely under the required moments. Expectation convergence
needs uniform integrability; it holds for this finite-action bounded-score model,
because Cauchy--Schwarz bounds $\|T_G\|$ by the maximum score norm.
Fixed additive $\eta>0$ in $s_G+\eta$ changes the limit to $g/(\sigma+\eta)$.
Using divisor $G-1$ instead of $G$ multiplies $T_G$ by $\sqrt{(G-1)/G}$ for each
nonconstant group, before any additive epsilon is introduced.

For a single fixed context the asymptotic direction agrees with $g$, but magnitude
is scaled. Across contexts, $\mathbb E_x[g(x)/\sigma(x)]$ reweights questions and
can change the overall direction. It is not generally $\nabla\mathbb E_x\mu(x)$
or $\nabla\mathbb E_x[\mu(x)/\sigma(x)]$, since the latter also differentiates
$\sigma$. Even at one context a multidimensional field $g/\sigma$ is not generally
conservative: symmetric cross-partials would require
$(\partial_j\sigma)(\partial_i\mu)=(\partial_i\sigma)(\partial_j\mu)$.
This is not automatic. A frozen-batch surrogate still has a well-defined scalar
objective; the claim concerns existence of a single global expected-return
objective generating the whole changing on-policy vector field.

### Result 4: binary rewards and uninformative groups

For binary rewards let $q=\Pr(R=1)\in(0,1)$, $K\sim\operatorname{Binomial}(G,q)$,
and $m_b=\mathbb E[S\mid R=b]$. Since $g=q(1-q)(m_1-m_0)$,
conditioning on $K$ yields
$$
\mathbb E[T_G\mid K]=\frac{\sqrt{K(G-K)}}G(m_1-m_0),\qquad
\boxed{\mathbb ET_G=\frac{\mathbb E\sqrt{K(G-K)}}{Gq(1-q)}g.}
$$
This special case preserves the fixed-context expectation direction; at $G=2$
the factor equals one. It does not generalize to multilevel or continuous rewards.
The zero-variance group probability is $q^G+(1-q)^G$. Sparse rewards therefore
can waste many groups. At $q=0,1$, rewards are constant and $g=0$, so the displayed
formula must not be evaluated by dividing by zero.

For exactly equal rewards, centered, LOO, and our standardized reward updates are
zero. Vanilla REINFORCE need not vanish, even in expectation conditional on the
event that the sampled group has equal rewards. If the reward distribution itself
is constant, its unconditional expectation is zero, but individual estimates need
not vanish. A KL penalty can still update the policy. For deterministic bandit rewards
with distinct levels, constant groups have probability $\sum_a p_a^G$; if levels
coincide, first combine probabilities by reward level. There is no general
closed-form standardized covariance asserted here. We use exact enumeration for
small deterministic cases and Monte Carlo for continuous rewards.

## 6. Computational and statistical trade-offs

| Dimension | Conventional PPO actor-critic | Outcome-supervised GRPO |
| --- | --- | --- |
| Advantage | Learned state/prefix values, often GAE | Same-question reward centering and standardization |
| Critic | Usually learned, possibly shared backbone | No learned value model |
| Bias | Bootstrap/value error, clipping, reuse | Self-inclusion, random normalization, clipping, reuse |
| Variance | Quality-dependent variance reduction | Depends on G, reward distribution, normalization |
| Sampling | Can use value generalization across states | Requires multiple responses per question |
| Memory | Critic parameters/gradients/optimizer/activations | Removes critic state but retains actor/reference/reward and group buffers |
| Compute | Additional value forwards/backward updates | Group generation/scoring can dominate saved critic work |
| Sparse rewards | May generalize through critic; not guaranteed | All-equal groups give zero reward signal |
| Credit assignment | Prefix-specific bootstrap predictions | Shared outcome signal at all response tokens |
| Stability | Clipping plus critic quality and tuning | Clipping plus group statistics, zero groups, KL tuning |
| LLM reasoning | Critic can be costly with long trajectories | Natural when verifiable outcome rewards and repeated solutions exist |

Let $B$ be the number of generated tokens, $P_V$ critic parameters, $G$ responses
per question, and $N$ questions. Value inference and optimization add roughly
$O(B c_V)$ arithmetic plus $O(P_V)$ parameter/optimizer storage (constants depend
on architecture and precision). GRPO removes that component, but generation costs
roughly $O(NG\bar T c_{\rm gen})$ and group statistics $O(NG)$; response storage is
$O(NG\bar T)$ before activation and vocabulary costs. Vector-valued bandit
estimators cost $O(NGK)$ for $K$ logits; this is not an LLM memory benchmark.
Sharing an actor/critic backbone, batching, caching, quantization, and sequence
length can substantially change actual savings. Neither method universally wins.

## 7. Numerical evidence and limitations

See the generated [verification report](../results/verification.md),
[metrics](../results/metrics.csv), and [summary](../results/summary.json).
Three scenarios use $p=(0.2,0.3,0.5)$: multilevel rewards $(0,1,4)$; the same
conditional means plus independent $N(0,0.7^2)$ noise; binary rewards $(0,0,1)$.
Each configuration uses 100,000 independent groups and seed 2201. Standard errors
describe independent group means; component intervals are pointwise normal
approximations, with no simultaneous-coverage claim. Methods share samples within
each configuration, so between-method errors are correlated.

Exact enumeration proves implementation agreement only for the tested finite
models; algebra establishes the general stated iid identities. Monte Carlo
supports, but cannot prove, those identities. Direction and norm of an MC mean
are nonlinear plug-in diagnostics; their own confidence intervals are not claimed.
No general standardized variance formula, convergence theorem, monotonic-return
guarantee, LLM performance ranking, or real-world memory saving is established.
Full token-level GRPO additionally involves length weights, frozen old policies,
clipping, reference regularization, and changing sampling distributions. Those
effects are not covered by the fixed-context unclipped proofs above.