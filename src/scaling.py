"""Scaling study: how does kernelised FQI behave as the number of inputs d grows?

Dequantization is a statement about scaling with the problem size, so this script varies the input
dimension d (= number of qubits of the matching PQC) on a synthetic MDP family whose optimal Q-function
is known in closed form, and measures the base paper's loss L(Q) = E_{(s,a)~U} |Q*(s,a) - Q(s,a)|.

The "sticky-reset" MDP (any d):
  * states s in [-pi/2, pi/2]^d, two actions;
  * reward r(s, a) = <O_a> of a random d-qubit, L-layer data re-uploading PQC (the "teacher"), rescaled to
    [-1, 1], so the reward lies in the quantum learner's PQC model class and in the PQC kernel's RKHS;
  * transitions: with probability p the state stays, otherwise it is redrawn uniformly (from a fixed pool of
    60,000 uniform states whose teacher rewards are precomputed; the last 4,000 are held out for testing).
For this MDP the Bellman optimality equation has the closed-form solution
  c     = E_s[max_a r(s, a)] / (1 - gamma)        (expectation over the redraw distribution)
  V*(s) = (max_a r(s, a) + gamma (1 - p) c) / (1 - gamma p)
  Q*(s,a) = r(s, a) + gamma (p V*(s) + (1 - p) c),
so Q* is exact for any d. Q* contains max_a r(s, a), which is not in the RKHS, so Bellman closure holds only
approximately - a realistic, mild violation (the paper's Appendix H setting).

Learners (Algorithm 1 of the base paper: fresh uniform samples every iteration):
  k_deg : PQC kernel with degeneracy (binomial) weights - polynomially decaying, product structure
  k_degb: k_deg plus a constant (extra weight on the zero frequency, i.e. a bias term). Under degeneracy
          weights the zero frequency's weight shrinks like (3/8)^d, so a constant offset in Q* - which the PQC's
          trainable output bias fits for free - becomes expensive in the RKHS norm: a concrete instance of the
          paper's alignment condition. Raising w_0 is a valid choice of reweighting for the classical learner.
  k_uni : PQC kernel with uniform weights on every distinct frequency - violates Assumption 7.5 as d grows
  pqc   : the PQC itself (same architecture as the teacher), trained by Adam, 300 steps per iteration

Round 3 adds
  k_band: the same kernel split into bands by interaction order, with one weight per band chosen by
          maximising the GP marginal likelihood of the Bellman targets (src/bandkernel.py); refitted at
          iterations 2, 6 and 16. k_deg (all weights 1) and k_degb (larger constant weight) are special cases.
and a second teacher, 'mlp': rewards from a random one-hidden-layer tanh network instead of a PQC, so the
reward is *not* in the PQC model class or the kernel's RKHS (results are written with an 'mlp_' prefix).

Usage: python src/scaling.py kernel | bias | pqc | band | mlp | mlp_pqc
"""
import sys, os, json, time
import numpy as np
from models import PQCQ, KernelQ, Adam, pqc_kernel
from bandkernel import BandKernel

REFIT = (1, 5, 15)

GAMMA, P_STAY, L = 0.9, 0.5, 2
ITERS = 30
RIDGE = 3e-2
POOL = 60000
OUT = 'results/scaling'
GROUPS = [(0,), (1,)]


class StickyMDP:
    """States are drawn from a fixed pool of POOL uniform states (teacher rewards precomputed and cached),
    so the redraw distribution is uniform over the pool and c is computed exactly over it."""

    def __init__(self, d, seed, teacher='pqc'):
        self.d, self.kind = d, teacher
        if teacher == 'pqc':
            rng = np.random.default_rng(10_000 + 97 * d + seed)
            self.teacher = PQCQ(L, GROUPS, trainable_scaling=False, nq=d)
            p = self.teacher.init(rng)
            nA = 2
            p[self.teacher.n_var:self.teacher.n_var + nA] = 1.0      # beta = 1
            p[self.teacher.n_var + nA:] = 0.0                       # c = 0
            self.tp = p
            cache = f'{OUT}/pool_d{d}_s{seed}.npz'
        else:                                                    # random tanh network, 32 hidden units
            rng = np.random.default_rng(20_000 + 97 * d + seed)
            self.W1 = rng.normal(0, 1.5 / np.sqrt(d), (d, 32)); self.b1 = rng.normal(0, 0.5, 32)
            self.W2 = rng.normal(0, 1 / np.sqrt(32), (32, 2))
            cache = f'{OUT}/pool_mlp_d{d}_s{seed}.npz'
        if os.path.exists(cache):
            z = np.load(cache); self.S, Rraw = z['S'], z['R']
        else:
            self.S = self.states(rng, POOL)
            Rraw = self._raw(self.S)
            os.makedirs(OUT, exist_ok=True)
            np.savez_compressed(cache, S=self.S, R=Rraw)
        self.scale = 1.0 / (1.05 * np.abs(Rraw).max())
        self.R = Rraw * self.scale
        self.c = self.R.max(1).mean() / (1 - GAMMA)
        self.vmax = 1.0 / (1 - GAMMA)

    def states(self, rng, n):
        return rng.uniform(-np.pi / 2, np.pi / 2, (n, self.d))

    def _raw(self, S):
        if self.kind == 'mlp':
            return np.tanh(S @ self.W1 + self.b1) @ self.W2
        out = [self.teacher.q(self.tp, S[i:i + 1000]) for i in range(0, len(S), 1000)]
        return np.concatenate(out)

    def reward(self, S):
        return self._raw(S) * self.scale

    def qstar(self, S):
        R = self.reward(S)
        V = (R.max(1) + GAMMA * (1 - P_STAY) * self.c) / (1 - GAMMA * P_STAY)
        return R + GAMMA * (P_STAY * V[:, None] + (1 - P_STAY) * self.c)

    def test_set(self, seed, n=4000):
        """Held-out pool states (the last n of the pool are never used for training)."""
        return self.S[-n:], self.qstar_idx(np.arange(POOL - n, POOL))

    def qstar_idx(self, idx):
        R = self.R[idx]
        V = (R.max(1) + GAMMA * (1 - P_STAY) * self.c) / (1 - GAMMA * P_STAY)
        return R + GAMMA * (P_STAY * V[:, None] + (1 - P_STAY) * self.c)

    def sample(self, rng, m):
        n_tr = POOL - 4000
        i = rng.integers(0, n_tr, m)
        A = rng.integers(0, 2, m)
        R = self.R[i, A]
        stay = rng.random(m) < P_STAY
        j = np.where(stay, i, rng.integers(0, POOL, m))
        return self.S[i], A, R, self.S[j]


def run_kernel(d, m, kind, seed, teacher='pqc'):
    env = StickyMDP(d, seed, teacher)
    rng = np.random.default_rng(seed)
    test, qs = env.test_set(seed)
    lam = np.ones((L, d))
    if kind == 'k_deg':
        kern = lambda A, B: pqc_kernel(A, B, lam)
    elif kind == 'k_degb':                       # same kernel, extra weight on the zero frequency (a bias)
        kern = lambda A, B: pqc_kernel(A, B, lam) + 1.0
    elif kind == 'k_band':
        kern = BandKernel(d, L)
    else:
        kern = lambda A, B: pqc_kernel(A, B, lam, weights='uniform')
    ridge = RIDGE
    wrng = np.random.default_rng(500 + seed)
    V = env.vmax
    kq = None
    qf = lambda S: np.zeros((len(S), 2)) if kq is None else np.clip(kq.q(S), -1, 1) * V
    t0 = time.time()
    curve = []
    for k in range(ITERS):
        S, A, R, S2 = env.sample(rng, m)
        y = (R + GAMMA * qf(S2).max(1)) / V
        if kind == 'k_band' and k in REFIT:
            kern.fit_weights(S, A, y, 2, wrng)
            ridge = kern.ridge
        kq = KernelQ(kern, 2, ridge).fit(S, A, y)
        if (k + 1) % 10 == 0:
            curve.append(float(np.abs(qs - qf(test)).mean() / V))
    t = time.time() - t0
    out = dict(d=d, m=m, model=kind, seed=seed, teacher=teacher, loss=curve[-1], curve=curve, time=t,
               time_per_iter=t / ITERS)
    if kind == 'k_band':
        out['weights'] = kern.history
    return out


def run_pqc(d, m, seed, steps=300, teacher='pqc'):
    env = StickyMDP(d, seed, teacher)
    rng = np.random.default_rng(seed)
    test, qs = env.test_set(seed)
    pq = PQCQ(L, GROUPS, trainable_scaling=False, nq=d)
    p = pq.init(rng); opt = Adam(pq.n_params, 0.02)
    V = env.vmax
    qf = lambda S: np.clip(pq.q(p, S), -1, 1) * V
    t0 = time.time()
    curve = []
    for k in range(ITERS):
        S, A, R, S2 = env.sample(rng, m)
        y = (R + GAMMA * qf(S2).max(1)) / V
        for _ in range(steps):
            idx = rng.integers(0, m, 128)
            _, g = pq.loss_grad(p, S[idx], A[idx], y[idx])
            p = opt.step(p, g)
        if (k + 1) % 10 == 0:
            curve.append(float(np.abs(qs - qf(test)).mean() / V))
    t = time.time() - t0
    return dict(d=d, m=m, model='pqc', seed=seed, teacher=teacher, loss=curve[-1], curve=curve, time=t, time_per_iter=t / ITERS,
                steps=steps)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    which = sys.argv[1]
    jobs = []
    if which == 'kernel':
        for seed in range(3):
            for d in (2, 4, 6, 8, 10, 12):
                for m in (250, 500, 1000, 2000, 4000):
                    for kind in ('k_deg', 'k_uni'):
                        jobs.append((kind, d, m, seed))
    elif which == 'bias':
        for seed in range(3):
            for d in (2, 4, 6, 8, 10, 12):
                for m in (250, 500, 1000, 2000, 4000):
                    jobs.append(('k_degb', d, m, seed))
    elif which == 'band':
        for m in (1000, 4000):
            for d in (2, 4, 6, 8, 10, 12):
                for seed in range(3):
                    jobs.append(('k_band', d, m, seed))
    elif which == 'mlp':
        for m in (1000, 4000):
            for d in (2, 4, 6, 8, 10, 12):
                for seed in range(3):
                    for kind in ('k_deg', 'k_degb', 'k_band', 'k_uni'):
                        jobs.append((kind, d, m, seed))
    elif which == 'mlp_pqc':
        for d in (2, 4, 6, 8):
            for seed in range(3):
                jobs.append(('pqc', d, 2000, seed))
    else:
        for seed in range(3):                  # d = 10 costs ~50 CPU-minutes per run: one seed only
            for d in (2, 4, 6, 8, 10):
                if d < 10 or seed == 0:
                    jobs.append(('pqc', d, 2000, seed))
    if len(sys.argv) > 3:                       # optional sharding: python scaling.py kernel <i> <n>
        i, n = int(sys.argv[2]), int(sys.argv[3])
        jobs = jobs[i::n]
    elif len(sys.argv) > 2 and sys.argv[2] == 'rev':   # a second worker can run the same list backwards
        jobs = jobs[::-1]
    teacher = 'mlp' if which.startswith('mlp') else 'pqc'
    pre = 'mlp_' if teacher == 'mlp' else ''
    for kind, d, m, seed in jobs:
        f = f'{OUT}/{pre}{kind}_d{d}_m{m}_s{seed}.json'
        if os.path.exists(f):
            continue
        try:                                    # claim the job, so two workers never run the same one
            os.close(os.open(f + '.lock', os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        res = run_kernel(d, m, kind, seed, teacher) if kind != 'pqc' else run_pqc(d, m, seed, teacher=teacher)
        json.dump(res, open(f, 'w'))
        os.remove(f + '.lock')
        print(kind, d, m, seed, round(res['loss'], 4), round(res['time'], 1), flush=True)
