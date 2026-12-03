"""PQC Q-functions (quantum Q-learning models) and their classical counterparts (PQC-inspired kernels)."""
import numpy as np
from qsim import Circuit, z_signs

# ==========================================================================================
# PQC Q-function (Skolik et al. 2022 style): data re-uploading, RX encoding, RY-RZ layers,
# CZ ring, final RY-RZ layer, readout Q(s,a) = V * (beta_a <O_a> + c_a)
# ==========================================================================================


class PQCQ:
    def __init__(self, n_layers, obs_groups, trainable_scaling, nq=4, vscale=1.0):
        self.L, self.nq, self.ts = n_layers, nq, trainable_scaling
        self.nA = len(obs_groups)
        self.signs = z_signs(nq, obs_groups)
        self.vscale = vscale
        ops, kinds = [], []      # kinds: ('enc', l, q) or ('var', k)
        k = 0
        for l in range(n_layers):
            for q in range(nq):
                ops.append(('rx', q)); kinds.append(('enc', l, q))
            for q in range(nq):
                ops.append(('ry', q)); kinds.append(('var', k)); k += 1
                ops.append(('rz', q)); kinds.append(('var', k)); k += 1
            ops.append(('cz_ring', None))
        for q in range(nq):
            ops.append(('ry', q)); kinds.append(('var', k)); k += 1
            ops.append(('rz', q)); kinds.append(('var', k)); k += 1
        self.circ = Circuit(nq, ops)
        self.kinds = kinds
        self.n_var = k
        self.n_lam = n_layers * nq if trainable_scaling else 0
        self.n_params = self.n_lam + self.n_var + 2 * self.nA
        self.enc_pos = np.array([i for i, kd in enumerate(kinds) if kd[0] == 'enc'])
        self.enc_lq = np.array([(kd[1], kd[2]) for kd in kinds if kd[0] == 'enc'])
        self.var_pos = np.array([i for i, kd in enumerate(kinds) if kd[0] == 'var'])

    def init(self, rng):
        lam = np.ones(self.n_lam)
        th = rng.uniform(-np.pi, np.pi, self.n_var)
        beta = np.full(self.nA, 0.5); c = np.full(self.nA, 0.5)
        return np.concatenate([lam, th, beta, c])

    def split(self, p):
        a = self.n_lam; b = a + self.n_var
        return p[:a], p[a:b], p[b:b + self.nA], p[b + self.nA:]

    def lambdas(self, p):
        lam, _, _, _ = self.split(p)
        return lam.reshape(self.L, self.nq) if self.ts else np.ones((self.L, self.nq))

    def angles(self, p, x):
        lam = self.lambdas(p)
        _, th, _, _ = self.split(p)
        B = x.shape[0]
        A = np.empty((B, self.circ.n_rot))
        A[:, self.enc_pos] = lam[self.enc_lq[:, 0], self.enc_lq[:, 1]][None] * x[:, self.enc_lq[:, 1]]
        A[:, self.var_pos] = th[None]
        return A

    def q(self, p, x):
        """Normalised Q-values (B, nA); multiply by vscale for the real scale."""
        _, _, beta, c = self.split(p)
        E = self.circ.expvals(self.angles(p, x), self.signs)
        return E * beta[None] + c[None]

    def loss_grad(self, p, x, a, y):
        """MSE between normalised Q(x,a) and normalised targets y; returns loss, gradient."""
        lam = self.lambdas(p)
        _, _, beta, c = self.split(p)
        A = self.angles(p, x)
        B = x.shape[0]; bi = np.arange(B)
        E = self.circ.expvals(A, self.signs)
        Ea = E[bi, a]
        pred = beta[a] * Ea + c[a]
        err = pred - y
        loss = np.mean(err ** 2)
        g_pred = 2 * err / B
        # per-sample observable (dL/dE_a) * O_a, differentiated by the adjoint method
        obs = (g_pred * beta[a])[:, None] * self.signs[:, a].T
        g_ang = self.circ.adjoint_grads(A, obs)
        g = np.zeros(self.n_params)
        if self.ts:
            gl = np.zeros((self.L, self.nq))
            contrib = g_ang[:, self.enc_pos] * x[:, self.enc_lq[:, 1]]
            np.add.at(gl, (self.enc_lq[:, 0], self.enc_lq[:, 1]), contrib.sum(0))
            g[:self.n_lam] = gl.ravel()
        g[self.n_lam:self.n_lam + self.n_var] = g_ang[:, self.var_pos].sum(0)
        gb = np.zeros(self.nA); gc = np.zeros(self.nA)
        np.add.at(gb, a, g_pred * Ea); np.add.at(gc, a, g_pred)
        g[self.n_lam + self.n_var:self.n_lam + self.n_var + self.nA] = gb
        g[self.n_lam + self.n_var + self.nA:] = gc
        return loss, g


class Adam:
    def __init__(self, n, lr, b1=0.9, b2=0.999):
        self.m = np.zeros(n); self.v = np.zeros(n); self.t = 0; self.lr, self.b1, self.b2 = lr, b1, b2

    def step(self, p, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t); vh = self.v / (1 - self.b2 ** self.t)
        return p - self.lr * mh / (np.sqrt(vh) + 1e-8)


# ==========================================================================================
# PQC-inspired kernels (Rodriguez-Grasa et al. 2026, Eq. 4.26) for RX(lambda * x) re-uploading.
# For one encoding gate RX(lambda x) the frequency differences are {-lambda, 0, +lambda} with
# degeneracies {1, 2, 1}; weighting every frequency by its degeneracy gives, per gate,
# (2 + 2 cos(lambda d)) / 4 = cos^2(lambda d / 2), and the full kernel is the product over gates.
# ==========================================================================================


def pqc_kernel(X, Y, lam, weights='degeneracy'):
    """X: (n,d), Y: (m,d) encoding angles; lam: (L,d) encoding scalings. Returns (n,m)."""
    K = np.ones((X.shape[0], Y.shape[0]))
    L = lam.shape[0]
    for j in range(X.shape[1]):
        D = X[:, j:j + 1] - Y[None, :, j]
        if weights == 'degeneracy':
            if np.all(lam[:, j] == lam[0, j]):
                K *= np.cos(lam[0, j] * D / 2) ** (2 * L)
            else:
                for l in range(L):
                    K *= np.cos(lam[l, j] * D / 2) ** 2
        elif weights == 'uniform':           # equal weight on every distinct integer frequency
            assert np.allclose(lam, 1.0)
            k = np.ones_like(D)
            for f in range(1, L + 1):
                k += 2 * np.cos(f * D)
            K *= k / (2 * L + 1)
        else:
            raise ValueError(weights)
    return K


def prior_kernel(X, Y, L, mu=1.0, sigma=0.0):
    """Degeneracy kernel averaged over a Gaussian prior lambda ~ N(mu, sigma^2) on every scaling:
    E[cos^2(lambda d/2)] = 1/2 + 1/2 cos(mu d) exp(-sigma^2 d^2 / 2)."""
    K = np.ones((X.shape[0], Y.shape[0]))
    for j in range(X.shape[1]):
        D = X[:, j:j + 1] - Y[None, :, j]
        K *= (0.5 + 0.5 * np.cos(mu * D) * np.exp(-0.5 * sigma ** 2 * D ** 2)) ** L
    return K


class KernelQ:
    """Kernel ridge regression Q-function, one regressor per action (product with a one-hot action
    kernel, which spans every function of a discrete action).
    `cache` (a dict shared across iterations) reuses Gram factorisations and cross-kernels when the
    training inputs are unchanged between FQI iterations (offline data) - a pure speed-up."""

    def __init__(self, kern, nA, ridge, cache=None):
        self.kern, self.nA, self.ridge = kern, nA, ridge
        self.Xa = [None] * nA; self.alpha = [None] * nA
        self.cache = cache

    def fit(self, X, a, y):
        key = None
        if self.cache is not None:
            key = (hash(X.tobytes()), hash(a.tobytes()))
            if self.cache.get('fit_key') != key:
                self.cache.clear(); self.cache['fit_key'] = key
        for b in range(self.nA):
            m = a == b
            if not m.any():
                self.Xa[b] = None; continue
            if key is not None and ('chol', b) in self.cache:
                Xb, Lc = self.cache[('chol', b)]
            else:
                Xb = X[m]
                Lc = np.linalg.cholesky(self.kern(Xb, Xb) + self.ridge * np.eye(len(Xb)))
                if key is not None:
                    self.cache[('chol', b)] = (Xb, Lc)
            self.alpha[b] = np.linalg.solve(Lc.T, np.linalg.solve(Lc, y[m]))
            self.Xa[b] = Xb
        return self

    def q(self, X):
        out = np.zeros((X.shape[0], self.nA))
        for b in range(self.nA):
            if self.Xa[b] is None:
                continue
            ck = ('cross', b, hash(X.tobytes())) if self.cache is not None else None
            if self.cache is not None and ck in self.cache:
                out[:, b] = self.cache[ck] @ self.alpha[b]; continue
            Kx = np.concatenate([self.kern(X[i:i + 4096], self.Xa[b]) for i in range(0, X.shape[0], 4096)])
            if self.cache is not None and X.shape[0] <= 5000:
                self.cache[ck] = Kx
            out[:, b] = Kx @ self.alpha[b]
        return out
