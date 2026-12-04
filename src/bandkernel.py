"""Band-weighted PQC kernel with weights chosen from data (round 3).

The degeneracy-weighted kernel of an L-layer RX re-uploading encoding factorises over inputs,
    k(z, z') = prod_j cos^{2L}(delta_j / 2),   delta = z - z',
and each factor splits into its zero-frequency part a0 = C(2L, L) / 4^L and the rest g_j(delta_j).
Expanding the product groups the frequencies by *interaction order* k, the number of inputs whose
frequency is non-zero:
    k(z, z') = sum_{k=0}^{d} B_k(z, z'),     B_k = a0^(d-k) * e_k(g_1, ..., g_d),
with e_k the elementary symmetric polynomials. B_0 = a0^d is the constant (zero-frequency) band.
Each band is itself a valid kernel, so any non-negative band weights theta_k give a valid kernel
    K_theta = sum_k theta_k B_k,
a family of reweightings w in the sense of the base paper's Eq. (4.26) that keeps the
product-structure cost: O(d^2) per kernel entry. theta = 1 recovers the degeneracy kernel;
raising theta_0 is the "kernel + constant" fix of round 2.

The rule: choose theta (and the ridge) by maximising the Gaussian-process marginal likelihood of
the current Bellman targets on a small subsample (empirical Bayes). This needs no access to the
quantum model and no rollouts, and costs a few small Cholesky factorisations per refit.
"""
from math import comb
import numpy as np
from scipy.optimize import minimize


def a0_of(L):
    return comb(2 * L, L) / 4 ** L


def band_grams(X, Y, L):
    """(d+1, n, m) array of band kernels B_k between rows of X and Y (encoding scalings = 1)."""
    n, d = X.shape
    a0 = a0_of(L)
    E = np.zeros((d + 1, n, Y.shape[0]))
    E[0] = 1.0
    for j in range(d):
        g = np.cos((X[:, j:j + 1] - Y[None, :, j]) / 2) ** (2 * L) - a0
        for k in range(j + 1, 0, -1):
            E[k] += g * E[k - 1]
    for k in range(d + 1):
        E[k] *= a0 ** (d - k)
    return E


class BandKernel:
    """Callable kernel K_theta(X, Y); theta and the ridge are updated in place by fit_weights."""

    def __init__(self, d, L):
        self.d, self.L = d, L
        self.theta = np.ones(d + 1)
        self.ridge = None
        self.history = []

    def norm(self):
        # diagonal of K_theta (the same for every z): sum_k theta_k B_k(z, z)
        a0 = self.a0
        return float(sum(self.theta[k] * a0 ** (self.d - k) * comb(self.d, k) * (1 - a0) ** k
                         for k in range(self.d + 1)))

    @property
    def a0(self):
        return a0_of(self.L)

    def __call__(self, X, Y, chunk=1024):
        w = self.theta / self.norm()                  # unit diagonal, like the other kernels
        out = np.empty((X.shape[0], Y.shape[0]))
        for i in range(0, X.shape[0], chunk):
            out[i:i + chunk] = np.tensordot(w, band_grams(X[i:i + chunk], Y, self.L), 1)
        return out

    def fit_weights(self, X, a, y, nA, rng, n_sub=800, ridge_bounds=(1e-4, 0.3)):
        """Empirical Bayes: maximise sum over actions of the GP log marginal likelihood of y."""
        per = max(50, n_sub // nA)
        sets = []
        for b in range(nA):
            idx = np.flatnonzero(a == b)
            if len(idx) < 10:
                continue
            idx = rng.choice(idx, min(per, len(idx)), replace=False)
            sets.append((band_grams(X[idx], X[idx], self.L), y[idx]))
        D = self.d + 1

        def nlml(par):
            th, s2 = np.exp(par[:D]), np.exp(par[D])
            f, g = 0.0, np.zeros(D + 1)
            for B, yy in sets:
                K = np.tensordot(th, B, 1) + s2 * np.eye(len(yy))
                try:
                    C = np.linalg.cholesky(K)
                except np.linalg.LinAlgError:
                    return 1e10, np.zeros(D + 1)
                al = np.linalg.solve(C.T, np.linalg.solve(C, yy))
                Ki = np.linalg.solve(C.T, np.linalg.solve(C, np.eye(len(yy))))
                f += 0.5 * yy @ al + np.log(np.diag(C)).sum()
                M = np.outer(al, al) - Ki
                g[:D] -= 0.5 * th * np.einsum('kij,ij->k', B, M)
                g[D] -= 0.5 * s2 * np.trace(M)
            return f, g

        x0 = np.concatenate([np.log(self.theta), [np.log(self.ridge if self.ridge else 1e-2)]])
        bounds = [(-14, 8)] * D + [(np.log(1e-6), np.log(10.0))]
        r = minimize(nlml, x0, jac=True, method='L-BFGS-B', bounds=bounds, options=dict(maxiter=200))
        self.theta = np.exp(r.x[:D])
        # the ridge is relative to the unit-diagonal kernel used in __call__
        self.ridge = float(np.clip(np.exp(r.x[D]) / self.norm(), *ridge_bounds))
        self.history.append(dict(theta=(self.theta / self.norm()).tolist(), ridge=self.ridge, nlml=float(r.fun)))
        return self
