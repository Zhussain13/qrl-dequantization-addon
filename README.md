# Does quantum Q-learning keep its edge once you leave the theorem's assumptions?

**An empirical add-on to *Towards Surrogate Based Dequantization of Quantum Reinforcement Learning***
(Rodriguez-Grasa, Jerbi, Sanz & Sweke, [arXiv:2609.16266](https://arxiv.org/abs/2609.16266), Sept 2026)

Shaik Mohammed Zaheed Hussain · Department of CSE, CMR Institute of Technology, Bengaluru ·
[ORCID 0009-0003-8861-0064](https://orcid.org/0009-0003-8861-0064)

> **Status.** Round 1 (fixed and trainable encodings, three data regimes, CartPole and FrozenLake),
> **Round 2** (a 10× stronger quantum baseline, 10 seeds with corrected tests, and a 2–12 qubit scaling study) and
> **Round 3** (a data-driven rule for the kernel weights, tested on a second problem family) are complete.
> See [Round 2](#round-2-stronger-baseline-10-seeds-and-a-scaling-study) and
> [Round 3](#round-3-choosing-the-kernel-weights-from-data).
>
> This is independent follow-up work and is not affiliated with the authors of the base paper. All code,
> experiments, figures and text in this repository are my own; no code from the base paper's authors is used. Equation, assumption and condition numbers refer to arXiv:2609.16266 v1, and the
> paper's results are only restated where needed to explain what is being tested.

<p align="center"><img src="media/preview.gif" width="420" alt="Animated summary: a quantum agent and its classical kernel surrogate balancing the pole side by side, then the returns of every seed"></p>

<p align="center"><a href="media/qrl_dequantization_rounds1-3.mp4"><b>Watch the cinematic explainer, rounds 1–3 (98 s, MP4)</b></a> · <a href="media/qrl_dequantization_addon.mp4">original round-1 video (1 min)</a></p>

## Background

The base paper replaces quantum Q-learning with a classical algorithm, kernelised fitted Q-iteration (FQI),
whose kernel is built from the frequency spectrum of the quantum circuit's data encoding. It gives *sufficient
conditions* under which the classical algorithm provably learns a Q-function at least as good as the best one the
circuit can express (a "relative-to-best" dequantization). Besides conditions on the kernel weights (eigenvalue
decay, alignment with the Bellman targets, efficient evaluation) and Bellman closure, the analysis assumes:

* **uniformly random state–action samples** from a generative model (their Assumption 5.1), and
* **fixed data encodings** (their Section 4 lists trainable encodings as out of scope).

The paper has no experiments. Its Remark 8.1 suggests trying the algorithm as a heuristic outside these
conditions. This repository does that.

## Questions

1. Under the paper's own setting, does the kernel actually match quantum Q-learning that uses the same encoding?
2. Does that still hold with **correlated trajectory data**: a fixed random-policy dataset, and standard online
   ε-greedy replay?
3. What happens with **trainable data encodings**, the case the theory leaves open?

## What this repository adds

* **Closed-form PQC kernels for trainable encodings.** For re-uploading circuits the degeneracy-weighted kernel
  is $\prod_{j,l}\cos^2(\lambda_{lj}\delta_j/2)$. Averaging it over a Gaussian prior on the trainable scalings
  gives a fixed kernel with the same cost:
  $\prod_j[\tfrac12+\tfrac12\cos(\mu\delta_j)e^{-\sigma^2\delta_j^2/2}]^L$
  ([derivation](docs/closed_form_kernel.md)).
* **A matched experimental protocol.** The quantum agent and its classical surrogate run the *same* FQI loop on
  the *same* data (identical streams in the uniform and offline regimes; in the online regime each agent collects
  its own replay data with the same procedure) and differ only in the hypothesis class: a 4-qubit, 5-layer data re-uploading PQC versus
  kernel ridge regression. Three data regimes, two environments, 5 seeds each.
* **Round 2 (this update):** a 10× stronger quantum baseline, 10 seeds with Holm-corrected tests, a measurement
  of regression error inside FQI, and a scaling study from 2 to 12 qubits on an MDP with an exact Q*
  ([details below](#round-2-stronger-baseline-10-seeds-and-a-scaling-study)).
* **Round 3:** a general, cheap rule for the kernel weights *w* (the paper's alignment question): split the
  kernel into bands by interaction order and choose one weight per band by marginal likelihood
  ([details below](#round-3-choosing-the-kernel-weights-from-data)).
* **A self-contained NumPy implementation.** It includes a state-vector simulator with adjoint differentiation,
  checked against dense matrices, the parameter-shift rule and finite differences (`tests/test_core.py`).

## Results

*Sections 1–4 are round 1 (5 seeds, uncorrected p-values). Section 5 repeats the CartPole comparisons with 10
seeds, a stronger quantum baseline and Holm-corrected tests, and supersedes the round-1 statistics.*

### 1. Fixed encoding: the classical kernel matches or beats a quantum agent trained under the same FQI protocol

CartPole, greedy return (maximum 500), mean ± 95% CI over 5 seeds. *p*: Welch's t-test against the quantum agent.

| Data regime | Quantum Q-learning (PQC) | PQC kernel, degeneracy weights | PQC kernel, uniform weights |
|---|---:|---:|---:|
| Uniform generative model (the paper's setting) | 73 ± 101 | **298 ± 134** (*p* = 0.007) | 204 ± 99 (*p* = 0.034) |
| Offline random-policy trajectories | 91 ± 10 | 100 ± 59 (*p* = 0.70) | 106 ± 52 (*p* = 0.47) |
| Online ε-greedy replay | 116 ± 38 | 207 ± 200 (*p* = 0.28) | **262 ± 73** (*p* = 0.003) |

![Fixed encoding results](figs/Fig1_fixed_encoding.png)

* Under uniform sampling, the regime the theorem covers, the classical surrogate scored higher than the quantum
  agent with the same encoding and the same data (298 vs 73). **This gap is partly optimisation, not only model
  class:** kernel ridge regression solves each regression step exactly, while the PQC gets a fixed budget of
  100 Adam steps per iteration. The theorem compares against the *best* PQC, so the kernel beating an
  under-trained PQC is expected; the result to take away is that it at least matches it.
* With online replay, which the theorem does not cover, the uniform-weight kernel is still better
  (*p* = 0.003). Which weights work best depends on the data regime, so the reweighting vector *w*, which the
  paper's alignment condition (Condition 5) is about, matters in practice. Note that uniform weights do not decay,
  so this kernel does not satisfy the paper's Assumption 7.5 as the input dimension grows; at this size it works
  well anyway.
* With a fixed random-policy dataset every model stalls at about 100 steps. **Data coverage, not the model
  class, is the bottleneck there.**
* The kernel does not copy the quantum policy. Their greedy actions agree on only 50–77% of probe states, so
  the surrogate finds a *different* and usually better policy. That is the relative-to-best sense of the
  theorem, not simulation.

### 2. Trainable encodings: the trained spectrum moves, but the fixed kernel keeps up

| Data regime | Quantum, trainable encoding | Fixed kernel (λ = 1) | Prior-averaged kernel (σ = 0.5) | Kernel, scalings learned classically | Kernel with the PQC's own trained scalings |
|---|---:|---:|---:|---:|---:|
| Uniform | 237 ± 180 | 298 ± 134 (*p* = 0.48) | 176 ± 137 | 143 ± 31 | 112 ± 5 |
| Offline | 147 ± 86 | 100 ± 59 (*p* = 0.24) | 115 ± 69 | **323 ± 170** (*p* = 0.043) | 168 ± 172 |
| Online | 224 ± 210 | 207 ± 200 (*p* = 0.87) | 352 ± 196 | 193 ± 212 | 129 ± 35 |

![Trainable encoding results](figs/Fig2_trainable_encoding.png)

* Training really does move the spectrum: 64–76% of the learned scalings end up more than 0.5 away from their
  initial value of 1. Under uniform sampling the quantum agent **shrinks the cart-position and cart-velocity
  scalings to about 0.02**, so it learns to ignore those inputs.
* Even so, **the fixed-encoding kernel is not significantly worse than the trainable-encoding quantum agent in
  any regime** (*p* ≥ 0.24).
* Being in the same function space is not the same as being as good. Giving the kernel the quantum agent's
  *own* trained scalings was never significantly better than the fixed kernel. Under uniform sampling it
  inherits the agent's blind spot for the cart position and stalls at 109–118 steps in every seed.
* Learning the scalings classically from data alone, with no access to the quantum model, gave the best result
  on offline data (323 vs 147, *p* = 0.043).

### 3. Can a fixed kernel represent a circuit whose encoding was trained?

Random 4-input, 3-layer PQC functions with trained scalings λ ~ N(1, s²), fitted by kernel ridge regression
(relative test RMSE, 5 repetitions):

![Realizability](figs/Fig3_realizability.png)

With 4,000 samples and a spread of s = 0.6, the relative test error is 0.051 for the fixed kernel, 0.005 for
the closed-form prior-averaged kernel (σ = 0.3) and 0.0025 for an oracle kernel that knows the trained scalings.
The prior-averaged kernel stays within a factor of 2–3 of the oracle without knowing the trained circuit.
Unlike the oracle kernel, it is not guaranteed to contain the trained circuit's functions exactly, so these numbers
are best read as an empirical estimate of the approximation error β_K of the paper's Appendix H (relaxing Bellman
closure), which the authors leave to be controlled problem by problem.

### 4. FrozenLake: the paper's exact loss against Q*

FrozenLake has 16 states, so Q* is computed exactly and the base paper's loss
$\mathcal L(Q)=\mathbb E_{(s,a)}|Q^*-Q|$ can be measured directly.

| | Uniform: PQC | Uniform: kernel | Online: PQC | Online: kernel |
|---|---:|---:|---:|---:|
| Deterministic | 0.246 | **0.000** | 0.110 | **0.006** |
| Slippery | 0.129 | **0.088** | 0.093 | 0.087 |

![FrozenLake](figs/Fig4_frozenlake.png)

With binary basis encoding the PQC kernel becomes the identity on the 16 states, so the surrogate is exactly
tabular Q-learning and realizability holds trivially. This is a sanity check that the implementation recovers
the theory's prediction exactly.

## Round 2: stronger baseline, 10 seeds and a scaling study

Round 1 left three obvious objections: the quantum agent was under-trained, 5 seeds with uncorrected tests are
weak evidence, and 4 inputs say nothing about scaling. Round 2 addresses each one. All of it runs on a CPU; no
quantum hardware is used.

### 5. A 10× optimisation budget and 10 seeds

The quantum agents now also get **1,000 Adam steps per FQI iteration** (`pqc_1k`, `pqc_ts_1k`) instead of 100,
and every CartPole model has 10 seeds (5 for the two 1,000-step agents on offline data, where every model stalls).
Greedy return, mean with bootstrap 95% CI:

| Model | Uniform | Online | Offline |
|---|---:|---:|---:|
| Quantum, 100 steps | 52 [22, 93] | 159 [108, 225] | 110 [92, 131] |
| Quantum, 1,000 steps | 148 [99, 199] | 108 [82, 137] | 104 [71, 139] |
| Quantum, trainable encoding, 100 steps | 194 [141, 267] | 188 [129, 269] | 127 [93, 160] |
| Quantum, trainable encoding, 1,000 steps | 180 [135, 239] | 114 [82, 151] | 136 [109, 172] |
| Kernel, degeneracy weights | **347 [275, 417]** | 232 [129, 346] | 176 [107, 262] |
| Kernel, uniform weights | 180 [126, 235] | 237 [161, 316] | 126 [69, 214] |
| Kernel, prior-averaged (σ = 0.5) | 179 [130, 243] | **348 [263, 432]** | 146 [107, 189] |
| Kernel, scalings learned classically | 167 [120, 246] | 275 [175, 380] | **313 [256, 371]** |

![Round 2 CartPole results](figs/Fig5_round2_cartpole.png)

**Pre-registered comparisons.** Each kernel was compared with the *stronger* (1,000-step) quantum agent of the
matching kind: 15 Welch tests in total, Holm-corrected together. Four survive correction, all in favour of the
kernel; none of the 15 favours the quantum agent:

| Regime | Comparison | Difference | Hedges' *g* | *p* (Holm) |
|---|---|---:|---:|---:|
| Uniform | Kernel (degeneracy) vs quantum, 1,000 steps | +200 | 1.83 | 0.008 |
| Uniform | Kernel (degeneracy) vs quantum trainable, 1,000 steps | +167 | 1.50 | 0.034 |
| Online | Kernel (prior σ = 0.5) vs quantum trainable, 1,000 steps | +234 | 2.04 | 0.007 |
| Offline | Kernel (scalings learned) vs quantum trainable, 1,000 steps | +177 | 1.96 | 0.005 |

**More optimisation did not close the gap.** Ten times more steps helped the fixed-encoding agent under uniform
sampling (52 → 148, *p* = 0.011 uncorrected) but it stayed far below the kernel (347), and it did not help
anywhere else (the trainable agent and the online regime got slightly worse, not significantly).

### 6. Where the gap comes from: regression error inside FQI

FQI is a sequence of regression problems, so each run now logs the held-out error of every regression step
against its Bellman targets (mean over iterations 10–30; for the round-1 models this is measured on seeds 5–9).

![Regression error](figs/Fig6_regression_error.png)

The kernels fit the Bellman targets **5–25 times more accurately** than the quantum models (uniform sampling:
0.0006 for the degeneracy kernel vs 0.012 for the 1,000-step PQC), and 10× more Adam steps barely moved the
PQC's error (0.0146 → 0.0120). The quantum model's problem is not too few steps but how hard it is to optimise.
Kernel ridge regression solves each step exactly, which is precisely the property the base paper's algorithm
relies on.

### 7. Scaling from 2 to 12 qubits, against an exact Q*

Dequantization is a statement about scaling, so `src/scaling.py` builds a family of MDPs where the input dimension
*d* can grow and **Q\* is known in closed form**. The state is $s\in[-\pi/2,\pi/2]^d$, rewards come from a random
*d*-qubit, 2-layer re-uploading PQC "teacher" (observables $Z_0$, $Z_1$ for the two actions), and after each step
the state is kept with probability *p* = 0.5 or redrawn uniformly ("sticky reset"). With γ = 0.9,
$Q^*(s,a)=r(s,a)+\gamma\,[\,pV(s)+(1-p)c\,]$ with $V(s)=\frac{\max_a r(s,a)+\gamma(1-p)c}{1-\gamma p}$ and
$c=\frac{\mathbb E\max_a r}{1-\gamma}$. This is the paper's setting (uniform generative model, same encoding
for teacher and learner), and the loss $\mathcal L(Q)=\mathbb E|Q^*-Q|/V_{\max}$ is measured exactly on 4,000
held-out states. 3 teachers per *d*; *m* = samples per FQI iteration; 30 iterations.

![Scaling study](figs/Fig7_scaling.png)

| *d* (qubits) | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| Kernel, degeneracy weights (*m* = 4,000) | 0.017 | 0.012 | 0.035 | 0.035 | 0.159 | 0.195 |
| Kernel, uniform weights (*m* = 4,000) | 0.017 | 0.015 | 0.097 | 0.095 | 0.269 | 0.226 |
| **Kernel, degeneracy weights + constant (*m* = 4,000)** | **0.016** | **0.012** | **0.036** | **0.032** | **0.033** | **0.034** |
| Quantum PQC, 300 steps (*m* = 2,000) | 0.020 | 0.032 | 0.020 | 0.039 | 0.026 (1 teacher) | – |
| Kernel cost per iteration (s, *m* = 2,000) | 0.34 | 0.54 | 0.78 | 0.98 | 1.19 | 1.35 |
| Simulated PQC cost per iteration (s, *m* = 2,000) | 0.53 | 1.6 | 5.0 | 26 | 159 | – |

* **Uniform weights fail as *d* grows, as the theory predicts.** They violate the paper's eigenvalue-decay
  assumption (7.5), and at *d* ≥ 10 their loss is stuck near 0.23–0.27 and does not improve with more samples.
* **The degeneracy kernel also degrades at *d* ≥ 10, and the reason is the alignment condition.** Its weight on the
  constant (zero-frequency) component is $(3/8)^d$, which vanishes exponentially, while Q\* carries a large
  constant offset (the discounted future value). The kernel's prior is then misaligned with the target, exactly
  the failure the paper's Condition 5 rules out.
* **A one-line fix restores it.** Adding a constant to the kernel ($k+1$, i.e. raising the weight of the zero
  frequency) brings the loss to **0.012–0.036 at every *d* up to 12**, flat in *d*, at the same cost. This is a
  concrete, cheap instance of the open problem the authors flag: choosing the reweighting *w* so that alignment
  holds.
* With the fix the kernel matches the directly trained PQC at every size measured (0.02–0.04). Its cost grows
  slowly with *d*; the PQC's simulated cost grows exponentially. (Simulation cost is not hardware cost; the point is
  that the classical surrogate stays cheap, which is the paper's efficient-evaluation requirement.)

## Round 3: choosing the kernel weights from data

Round 2 showed that the kernel failed at 10–12 qubits because its weights were misaligned with Q\*, and that a
hand-picked fix (adding a constant) repaired it. Round 3 turns that fix into a general rule and tests it on a
problem that is *not* built from a quantum circuit.

### 8. The rule: band weights by marginal likelihood

For the RX re-uploading encoding the degeneracy kernel is a product over inputs,
$k(z,z')=\prod_j\cos^{2L}(\delta_j/2)$. Each factor splits into its constant part $a_0=\binom{2L}{L}/4^L$ and the
rest $g_j$, and expanding the product groups the frequencies by **interaction order** *k* (how many inputs carry a
non-zero frequency):

$$k(z,z')=\sum_{k=0}^{d}B_k(z,z'),\qquad B_k=a_0^{\,d-k}\,e_k(g_1,\dots,g_d),$$

with $e_k$ the elementary symmetric polynomials. Every band is a valid kernel, so
$K_\theta=\sum_k\theta_kB_k$ with $\theta_k\ge0$ is a reweighting *w* in the sense of the paper's Eq. (4.26). It
keeps the product structure (cost $O(d^2)$ per entry, no enumeration of the exponentially many frequencies);
$\theta=1$ is the degeneracy kernel and a larger $\theta_0$ is round 2's constant fix.

**Rule:** choose $\theta$ (and the ridge) by maximising the Gaussian-process marginal likelihood of the current
Bellman targets on an 800-point subsample, at FQI iterations 2, 6 and 16 (and 31 on CartPole) (`src/bandkernel.py`). It needs no access
to the quantum model, no rollouts and no hand tuning; each refit takes a few seconds.

### 9. Results on the two scaling problems (exact Q\*)

Same sticky-reset MDP as round 2, with two reward generators: the random PQC of round 2, and a **random tanh
network** (32 hidden units), which lies outside the PQC model class and the kernel's RKHS. Loss
$\mathcal L(Q)/V_{\max}$ against the exact Q\*, mean of 3 MDPs per *d*, kernels at *m* = 4,000, PQC at *m* = 2,000
(300 Adam steps per iteration):

| *d* (qubits) | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| **PQC rewards:** degeneracy weights | 0.017 | 0.012 | 0.035 | 0.035 | 0.159 | 0.195 |
| + constant (round 2) | 0.016 | 0.012 | 0.036 | 0.032 | 0.033 | 0.034 |
| **weights learned (round 3)** | **0.017** | **0.010** | **0.018** | **0.011** | **0.021** | **0.015** |
| quantum PQC | 0.020 | 0.032 | 0.020 | 0.039 | 0.026 | – |
| **Tanh-network rewards:** degeneracy weights | 0.012 | 0.012 | 0.039 | 0.042 | 0.116 | 0.113 |
| + constant (round 2) | 0.012 | 0.012 | 0.050 | 0.043 | 0.026 | 0.051 |
| **weights learned (round 3)** | **0.013** | **0.011** | **0.012** | **0.027** | **0.014** | **0.012** |
| quantum PQC | 0.022 | 0.041 | 0.038 | 0.070 | – | – |

![Learned kernel weights](figs/Fig8_learned_weights.png)

* **The learned weights give the lowest loss at every size on both problems** (within 0.001 of the best at
  *d* = 2), with errors of 0.010–0.027 up to 12 qubits, where the fixed degeneracy weights reach 0.11–0.20. With
  1,000 instead of 4,000 samples the learned kernel stays at 0.012–0.025 (`results/summary_round3.json`).
* **It also beats the directly trained quantum model on both problems**, by a factor of 1.1–3.9 at the sizes
  where the PQC was run, including the tanh-network problem where neither model class contains the rewards.
* **What it learns is simple and consistent.** The learned kernel puts 78–100% of its weight on interaction
  orders 0–2 (the constant, single inputs and pairs) at every *d*, whereas the degeneracy weights put most of
  theirs on high orders (only 0.2% on orders 0–2 at *d* = 12). The degeneracy kernel's prior is concentrated on
  frequencies the targets barely use, which is the misalignment the paper's Condition 5 rules out; learning the
  band weights moves that mass back to where the targets are.
* Cost: about 2× the fixed kernel per iteration (refits included), still 1.9–12 s per iteration at *m* = 4,000 for 2–12 inputs (PQC-reward runs).

### 10. CartPole: the rule does not improve returns there

On CartPole (4 inputs, 10 seeds per regime) the same rule did **not** improve the greedy return:

| Regime | Kernel, degeneracy w | Learned w + ridge (the rule) | Learned w, ridge fixed (post hoc) | Quantum, 1,000 steps | Quantum trainable, 1,000 steps |
|---|---:|---:|---:|---:|---:|
| Uniform | **347** [277, 418] | 210 [157, 281] | 221 [164, 297] | 148 [99, 198] | 180 [135, 238] |
| Online | 232 [132, 344] | 121 [81, 172] | **300** [199, 397] | 108 [82, 139] | 114 [82, 149] |
| Offline | 175 [106, 260] | 155 [115, 195] | **191** [105, 303] | 104 [71, 136] | 136 [109, 172] |

![Round 3 CartPole](figs/Fig9_round3_cartpole.png)

* Under uniform sampling the learned weights fit the Bellman targets better (held-out regression error 0.0003 vs
  0.0006) but the greedy return is lower (210 vs 347; *p* = 0.016 uncorrected, not significant after a Holm
  correction over the 18 CartPole comparisons). On CartPole a better Q-fit does not always give a better policy.
* On trajectory data (online, offline), letting the marginal likelihood also pick the ridge chose a very small
  ridge and overfitted the correlated samples (regression error 0.008 vs 0.002 online). Keeping the default ridge
  and learning only the band weights, an ablation added after seeing this, gave the best online and offline
  returns, but no CartPole difference survives the correction, so this is a hint, not a result.
* No version of the rule did worse than the 1,000-step quantum agents in any regime.

**Summary of round 3.** Measured the way the base paper measures success, by the distance to Q\*, choosing the
weights from data works: it fixes the alignment failure at every size tested, on a problem outside the PQC class
too. Measured by CartPole returns it gives no reliable gain, and its ridge should not be learned from correlated
trajectory data.

## My view

The base paper shows that, when its sufficient conditions hold, quantum Q-learning cannot hold an exponential
advantage over a classical surrogate. On these benchmarks the conclusion **seems to hold beyond the
assumptions of the proof**, and round 2 makes this considerably firmer:

1. **Leaving uniform sampling did not help the quantum model here.** With online replay the classical surrogate
   was still as good or better.
2. **Trainable encodings changed the spectrum but not the outcome.** On these tasks a kernel fixed in advance
   keeps up. A closed-form prior-averaged kernel covers the trained frequencies, and learning the scalings
   classically is the natural counterpart of training the encoding.
3. **The open question is the alignment condition, not realizability.** Which kernel weights work best changed
   with the data regime, and in the scaling study the only failure of the degeneracy kernel was a misaligned
   constant component, fixed by adding a constant to the kernel. Round 3 gives a general version of that fix,
   band weights chosen by marginal likelihood, which reached the lowest loss against Q\* at every size up to 12
   qubits on two problem families, one of them outside the PQC class. It did not improve CartPole returns, so it
   is a step towards the authors' open question, not a full answer.
4. **The gap with trained quantum agents is an optimisation gap.** With 10× more steps the PQC's regression error
   barely moved and the kernel still won every corrected comparison it was in. A kernel that solves each FQI step
   exactly is not just as expressive, it is much easier to train.

## Limitations

* CartPole and FrozenLake use 4 inputs; noiseless state-vector simulation throughout. The scaling study goes to
  12 qubits on a synthetic MDP whose rewards come from a PQC of the same encoding, which favours realizability;
  it says nothing about MDPs whose structure is unrelated to the circuit.
* The round-1 tables (5 seeds, 18 uncorrected tests) are kept for reference: under a Holm correction none of
  them would survive. Round 2 (10 seeds, 15 pre-registered, Holm-corrected tests) supersedes them.
* The quantum agents' budget is at most 1,000 Adam steps (batch 128) per FQI iteration, and 300 in the scaling
  study. Other optimisers, learning-rate schedules or warm starts might do better.
* Round 3's rule was designed after seeing round 2's failure mode, and its CartPole ablation (ridge fixed) was
  added after seeing the first CartPole result; both are labelled as such. The scaling problems use 3 MDPs per
  size.
* The PQC scaling run at *d* = 10 uses one teacher only (about 80 minutes per run on 2 CPU cores), and *d* = 12
  was not simulated.
* FrozenLake with binary basis encoding reduces the kernel to tabular Q-learning; it is a sanity check, not
  evidence about dequantization.
* Both sides use FQI with a fixed number of regression steps per iteration. This keeps the comparison matched
  but is not the deep-Q-network recipe of the original quantum agents. The PQC agents here are weaker than the
  best published quantum CartPole agents, so these results compare *hypothesis classes under one learner*, not
  state-of-the-art agents.
* γ = 0.99 on CartPole and 0.9 on FrozenLake; inputs scaled to [−π/2, π/2].

## Next steps

* Done in round 2: a scaling study (2–12 qubits), a 10× optimisation budget, 10 seeds with corrected tests.
* Done in round 3: a data-driven rule for the band weights. Open: a version that is robust on correlated
  trajectory data (e.g. choosing the ridge by held-out TD error) and a guarantee that it satisfies Condition 5.
* Scaling beyond 12 inputs with random-feature approximations of the kernel, and MDPs whose rewards are not
  generated by a PQC.
* The deep-Q-network recipe of the original quantum agents, and a few runs on quantum hardware.

## Reproduce

Python 3.10+ with NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`). No quantum SDK is needed.

```bash
python tests/test_core.py          # simulator, gradients and kernel realizability checks
./run_all.sh                       # every experiment (a few hours on 2 CPU cores) + statistics + figures
PYTHONPATH=src python src/fqi.py cartpole k_deg uniform 0    # a single run (about 1.5 minutes)
PYTHONPATH=src python src/analyze.py                         # tables and figures from results/
./run_round2.sh                                              # round 2: 1,000-step quantum agents, seeds 5-9
python src/scaling.py kernel; python src/scaling.py bias; python src/scaling.py pqc   # scaling study
python src/analyze_round2.py                                 # round-2 statistics and Fig5-Fig7
./run_round3.sh                                              # round 3: learned band weights (CartPole + scaling)
python src/analyze_round3.py                                 # round-3 statistics and Fig8-Fig9
python video/prepare.py && python video/render.py            # the explainer video, from real data
python video/vfx.py && python video/vfx.py join             # the cinematic rounds 1-3 video (silent; the soundtrack is muxed separately)
```

All per-run outputs (returns, learning curves, held-out TD error, probe-state Q-values, trained parameters and
encoding scalings) are in `results/fqi/`; the aggregate statistics are in `results/summary.json` and
`results/summary_round2.json` and `results/summary_round3.json`, and the scaling runs in `results/scaling/`.

## Repository layout

```
src/qsim.py           batched state-vector simulator, parameter-shift and adjoint gradients
src/models.py         PQC Q-function, PQC kernels (degeneracy, uniform, prior-averaged), kernel ridge Q-function
src/envs.py           CartPole-v1 physics and FrozenLake 4x4, batched NumPy
src/fqi.py            fitted Q-iteration for both model classes; uniform / offline / online data regimes
src/realizability.py  fixed vs prior-averaged vs oracle kernels on PQCs with trained encodings
src/analyze.py        statistics and figures (round 1)
src/scaling.py        sticky-reset MDP with exact Q*, 2-12 qubits, kernels vs PQC
src/analyze_round2.py round-2 statistics (Holm, Hedges' g, bootstrap CIs) and Fig5-Fig7
src/bandkernel.py     round 3: band decomposition of the PQC kernel, weights by marginal likelihood
src/analyze_round3.py round-3 statistics and Fig8-Fig9
docs/                 derivation of the closed-form kernels
video/                data preparation and renderer for the explainer video
results/, figs/, media/
```

## Citation

Please cite the base paper together with this repository (`CITATION.cff`):

> P. Rodriguez-Grasa, S. Jerbi, M. Sanz, R. Sweke. *Towards Surrogate Based Dequantization of Quantum
> Reinforcement Learning.* arXiv:2609.16266 (2026).

MIT licence.
