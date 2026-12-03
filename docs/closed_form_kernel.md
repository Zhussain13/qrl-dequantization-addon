# A closed-form PQC kernel for trainable data encodings

The surrogate of Rodriguez-Grasa, Jerbi, Sanz and Sweke (arXiv:2609.16266) is built from the frequency
spectrum of a **fixed** data encoding (their Eq. 4.26):

$$K_{(\mathcal D,w)}(z,z') = \frac{1}{\|w\|_2^2}\sum_{i=0}^{M} w_i^2 \cos\langle \omega_i, z-z'\rangle .$$

Their Section 4 notes that the analysis does not cover encodings whose gates carry trainable parameters,
which is how quantum Q-learning agents are usually built (e.g. Skolik et al., Quantum 2022). This note
gives the kernel used in this repository for that case.

## 1. One encoding gate

A re-uploading gate $R_X(\lambda x) = e^{-i\lambda x X/2}$ has eigenvalues $\pm\lambda/2$. In
$\langle\psi|U^\dagger(x) O U(x)|\psi\rangle$ every gate contributes a frequency difference
$\lambda(e-e')$ with $e,e'\in\{\pm\tfrac12\}$, i.e. $\{-\lambda,0,+\lambda\}$, reached by
$\{1,2,1\}$ eigenvalue pairs. Choosing every weight $w_\omega^2$ equal to this degeneracy gives

$$k_\lambda(\delta) = \frac{e^{-i\lambda\delta} + 2 + e^{i\lambda\delta}}{4} = \cos^2\!\left(\frac{\lambda\delta}{2}\right).$$

## 2. A full circuit

With $L$ re-uploading layers and $d$ inputs (input $j$ encoded by $R_X(\lambda_{l j} x_j)$ in layer $l$),
the frequency set is the Minkowski sum of the per-gate sets and the degeneracy-weighted kernel factorises:

$$K_\Lambda(x,x') = \prod_{j=1}^{d}\prod_{l=1}^{L}\cos^2\!\left(\frac{\lambda_{lj}(x_j-x'_j)}{2}\right).$$

For a fixed encoding ($\lambda_{lj}=1$) this is $\prod_j\cos^{2L}(\delta_j/2)$, whose Fourier weights are
the binomial coefficients $\binom{2L}{L+k}$: a product (bond-dimension-1) structure, so it is evaluated
exactly in $O(dL)$ per pair, as the base paper's efficiency condition requires. Every function the PQC can
express for these scalings lies in the RKHS of $K_\Lambda$ (checked numerically in `tests/test_core.py`).

## 3. Trainable scalings: average over a prior

When the $\lambda_{lj}$ are trained, the frequencies are unknown in advance. Averaging the kernel over
independent Gaussian priors $\lambda_{lj}\sim\mathcal N(\mu,\sigma^2)$, using
$\mathbb E[\cos(\lambda\delta)] = \cos(\mu\delta)\,e^{-\sigma^2\delta^2/2}$, gives a fixed kernel in
closed form:

$$\bar K_{\mu,\sigma}(x,x') = \prod_{j=1}^{d}\left[\frac12 + \frac12\cos\!\big(\mu(x_j-x'_j)\big)\,e^{-\sigma^2(x_j-x'_j)^2/2}\right]^{L}.$$

For $\sigma=0$ it reduces to the fixed-encoding kernel. For $\sigma>0$ its spectral measure has a Gaussian
density around every frequency of the fixed comb, so it puts weight on every frequency the trained
circuit can reach, with weights that decay away from $\mu$. The cost of evaluating it is unchanged.

## 4. Learning the scalings classically

The scalings can also be fitted from data alone, without access to the quantum model: one scaling per
input, chosen by held-out regression error of the current Bellman targets (`tune_scales` in `src/fqi.py`).
This is the classical counterpart of training the encoding, in the same way that choosing a kernel's
bandwidths is the counterpart of training its feature map.
