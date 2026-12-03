# Does quantum Q-learning keep its edge once you leave the theorem's assumptions?

**An empirical add-on to *Towards Surrogate Based Dequantization of Quantum Reinforcement Learning***
(Rodriguez-Grasa, Jerbi, Sanz & Sweke, [arXiv:2609.16266](https://arxiv.org/abs/2609.16266), Sept 2026)

Shaik Mohammed Zaheed Hussain · Department of CSE, CMR Institute of Technology, Bengaluru ·
[ORCID 0009-0003-8861-0064](https://orcid.org/0009-0003-8861-0064)

<p align="center"><img src="media/preview.gif" width="420" alt="Animated summary: a quantum agent and its classical kernel surrogate balancing the pole side by side, then the returns of every seed"></p>

<p align="center"><a href="media/qrl_dequantization_addon.mp4">Watch the 48-second wordless explainer (MP4)</a></p>

## Background

The base paper replaces quantum Q-learning with a classical algorithm, kernelised fitted Q-iteration (FQI),
whose kernel is built from the frequency spectrum of the quantum circuit's data encoding. It proves that, under
stated conditions, the classical algorithm learns a Q-function at least as good as the best one the circuit can
express (a "relative-to-best" dequantization). The proof covers:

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
  the *same* data stream and differ only in the hypothesis class: a 4-qubit, 5-layer data re-uploading PQC versus
  kernel ridge regression. Three data regimes, two environments, 5 seeds each.
* **A self-contained NumPy implementation.** It includes a state-vector simulator with adjoint differentiation,
  checked against dense matrices, the parameter-shift rule and finite differences (`tests/test_core.py`).

## Results

### 1. Fixed encoding: the classical kernel matches or beats quantum Q-learning

CartPole, greedy return (maximum 500), mean ± 95% CI over 5 seeds. *p*: Welch's t-test against the quantum agent.

| Data regime | Quantum Q-learning (PQC) | PQC kernel, degeneracy weights | PQC kernel, uniform weights |
|---|---:|---:|---:|
| Uniform generative model (the paper's setting) | 73 ± 101 | **298 ± 134** (*p* = 0.007) | 204 ± 99 (*p* = 0.034) |
| Offline random-policy trajectories | 91 ± 10 | 100 ± 59 (*p* = 0.70) | 106 ± 52 (*p* = 0.47) |
| Online ε-greedy replay | 116 ± 38 | 207 ± 200 (*p* = 0.28) | **262 ± 73** (*p* = 0.003) |

![Fixed encoding results](figs/Fig1_fixed_encoding.png)

* Under uniform sampling, the regime the theorem covers, the classical surrogate is not just as good: it is
  **about four times better** than the quantum agent with the same encoding and the same data.
* With online replay, which the theorem does not cover, the uniform-weight kernel is still better
  (*p* = 0.003). Which weights work best depends on the data regime, so the reweighting vector *w*, which the
  paper's alignment condition (Condition 5) is about, matters in practice.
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

## My view

The base paper shows that, in its setting, quantum Q-learning cannot hold an exponential advantage over a
classical surrogate. These experiments suggest the conclusion **travels further than the proof**:

1. **Leaving uniform sampling does not rescue the quantum model.** With online replay the classical surrogate
   is still as good or better.
2. **Trainable encodings change the spectrum but not the outcome.** On these tasks a kernel fixed in advance
   keeps up. A closed-form prior-averaged kernel covers the trained frequencies, and learning the scalings
   classically is the natural counterpart of training the encoding.
3. **The open question is the alignment condition, not realizability.** Which kernel weights work best changed
   with the data regime. A practical rule for choosing *w*, which the authors flag as open, looks like the key
   to making this dequantization work reliably.

## Limitations

* Small benchmarks (CartPole, 4×4 FrozenLake), 5 seeds per setting, noiseless state-vector simulation.
* Both sides use FQI with a fixed number of regression steps per iteration. This keeps the comparison matched
  but is not the deep-Q-network recipe of the original quantum agents. The PQC agents here are weaker than the
  best published quantum CartPole agents, so these results compare *hypothesis classes under one learner*, not
  state-of-the-art agents.
* γ = 0.99 on CartPole and 0.9 on FrozenLake; inputs scaled to [−π/2, π/2].

## Reproduce

Python 3.10+ with NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`). No quantum SDK is needed.

```bash
python tests/test_core.py          # simulator, gradients and kernel realizability checks
./run_all.sh                       # every experiment (a few hours on 2 CPU cores) + statistics + figures
PYTHONPATH=src python src/fqi.py cartpole k_deg uniform 0    # a single run (about 1.5 minutes)
PYTHONPATH=src python src/analyze.py                         # tables and figures from results/
python video/prepare.py && python video/render.py            # the explainer video, from real data
```

All per-run outputs (returns, learning curves, held-out TD error, probe-state Q-values, trained parameters and
encoding scalings) are in `results/fqi/`; the aggregate statistics are in `results/summary.json`.

## Repository layout

```
src/qsim.py           batched state-vector simulator, parameter-shift and adjoint gradients
src/models.py         PQC Q-function, PQC kernels (degeneracy, uniform, prior-averaged), kernel ridge Q-function
src/envs.py           CartPole-v1 physics and FrozenLake 4x4, batched NumPy
src/fqi.py            fitted Q-iteration for both model classes; uniform / offline / online data regimes
src/realizability.py  fixed vs prior-averaged vs oracle kernels on PQCs with trained encodings
src/analyze.py        statistics and figures
docs/                 derivation of the closed-form kernels
video/                data preparation and renderer for the explainer video
results/, figs/, media/
```

## Citation

Please cite the base paper together with this repository (`CITATION.cff`):

> P. Rodriguez-Grasa, S. Jerbi, M. Sanz, R. Sweke. *Towards Surrogate Based Dequantization of Quantum
> Reinforcement Learning.* arXiv:2609.16266 (2026).

MIT licence.
