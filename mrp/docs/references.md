# Verified References and Source Provenance

Checked against primary publisher, arXiv, or official repository pages on
2026-12-02. Titles and author order below follow the specified source version.
URL availability is time-dependent; `scripts/validate_project.py --check-links`
records actual HTTP results rather than treating a blocked request as a fake source.

## Required original papers

1. **Ronald J. Williams (1992).** *Simple statistical gradient-following algorithms
   for connectionist reinforcement learning.* Machine Learning 8, 229--256.
   [Publisher and DOI](https://link.springer.com/article/10.1007/BF00992696).
   [Author-hosted teaching copy](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf).
   Used for the likelihood-ratio/REINFORCE foundation and reinforcement baselines.
   The older copy has broken text encoding; its rendered pages remain readable.

2. **John Schulman, Sergey Levine, Pieter Abbeel, Michael Jordan, Philipp Moritz
   (2015).** *Trust Region Policy Optimization.* ICML, PMLR 37, 1889--1897.
   [Archival publication](https://proceedings.mlr.press/v37/schulman15.html).
   [Original PDF](https://proceedings.mlr.press/v37/schulman15.pdf).
   Used for the surrogate, performance-bound motivation, and practical average-KL
   update. Author order here follows PMLR; the arXiv version lists Moritz third.
   Do not merge the two metadata records silently.

3. **John Schulman, Philipp Moritz, Sergey Levine, Michael I. Jordan, Pieter Abbeel
   (2016).** *High-Dimensional Continuous Control Using Generalized Advantage
   Estimation.* ICLR 2016; arXiv preprint first submitted in 2015.
   [arXiv metadata](https://arxiv.org/abs/1506.02438).
   [Readable full text, v6](https://arxiv.org/html/1506.02438v6).
   Used for TD residuals, GAE Eq. (16), bias distinctions, and value regression.

4. **John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov
   (2017).** *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
   [Metadata](https://arxiv.org/abs/1707.06347).
   [Original PDF, v2](https://arxiv.org/pdf/1707.06347v2).
   Used for the clipped surrogate Eq. (7), combined policy/value/entropy objective
   Eq. (9), and rollout/optimization procedure. The arXiv HTML wrapper does not
   expose the actual paper body, so the PDF was inspected directly.

5. **Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi,
   Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo (2024).**
   *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.*
   arXiv:2402.03300.
   [Metadata](https://arxiv.org/abs/2402.03300).
   [Full text, v3](https://arxiv.org/html/2402.03300v3).
   Used for Sections 4.1.1--4.1.2, GRPO Eq. (3), KL proxy Eq. (4), and outcome
   supervision. Author list follows arXiv v3, not the shorter official README BibTeX.
   The paper's `std` notation alone does not determine `ddof` or epsilon handling.

## Additional primary and explanatory sources

6. **Arash Ahmadian, Chris Cremer, Matthias Galle, Marzieh Fadaee, Julia Kreutzer,
   Olivier Pietquin, Ahmet Ustun, Sara Hooker (2024).**
   *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human
   Feedback in LLMs.* arXiv:2402.14740.
   [Metadata](https://arxiv.org/abs/2402.14740).
   [Full text, v2, Section 2.3](https://arxiv.org/html/2402.14740v2).
   Used for RLOO in RLHF, not as the origin of leave-one-out baselines. Names are
   ASCII transliterations; the source spells Galle and Ustun with diacritics.
   This paper attributes the multi-sample baseline to Kool, van Hoof, and Welling
   (2019), *Buy 4 REINFORCE Samples, Get a Baseline for Free!*, an ICLR workshop
   paper. We do not claim priority for RLOO or its correction.

7. **John Schulman (2020).** *Approximating KL Divergence.*
   [Author's technical note](https://joschu.net/blog/kl-approx.html).
   Explanatory, not peer-reviewed. Used only for the nonnegative KL control-variate
   estimator cited by DeepSeekMath. The sampling-measure identity is also derived
   directly in this project's analysis and tested numerically.

## Code and implementation status

- [Official DeepSeek-Math repository](https://github.com/deepseek-ai/DeepSeek-Math):
  verified model, inference, and evaluation release. It is not treated as a
  complete released GRPO training implementation.
- All code in this local project was written specifically for the categorical
  bandit illustration using NumPy, Matplotlib, and pytest. No original author
  implementation is copied or presented as a local experiment.
- The presentation links to the public
   [project repository](https://github.com/cedricwangyu/ai-hw-fall-26/tree/main/mrp)
   over HTTPS. This project source is explicitly distinguished from the official
   upstream DeepSeek-Math repository.

## Claim attribution

| Claim | Status |
| --- | --- |
| REINFORCE baseline identity | Established; re-derived here |
| TRPO bound motivates conservative updates | Original paper; practical approximations retained |
| PPO clipped surrogate | Original PPO method, not an exact KL constraint |
| GAE bias/variance design | Original GAE analysis |
| Critic-free grouped normalization | Original GRPO design |
| LOO baseline and unbiasedness | Established estimator; re-derived and tested here |
| Centering shrinkage and covariance decomposition | Project derivations of statistical identities; no novelty claim |
| Three-action normalization counterexample | Project-constructed example; exact computation, no priority claim |
| Binary normalization factor and zero-group probability | Project derivation; no novelty claim |
| General LLM quality or memory superiority | Not established by this study |

No conjecture is used as a proven premise. Qualitative compute and stability
discussion is explicitly architecture- and distribution-dependent.