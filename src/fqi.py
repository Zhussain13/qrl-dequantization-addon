"""Fitted Q-iteration with a PQC (quantum Q-learning) or a PQC-inspired kernel (classical
surrogate), on CartPole and FrozenLake, under three data regimes:

  uniform : Algorithm 1 of Rodriguez-Grasa et al. (2026) - fresh uniform state-action samples from a
            generative model at every iteration (the regime their guarantees cover);
  offline : one fixed dataset of transitions from random-policy trajectories (correlated, concentrated);
  online  : each agent collects its own epsilon-greedy trajectories into a replay buffer (standard RL).

Usage: python src/fqi.py <env> <model> <regime> <seed>
  env    : cartpole | frozenlake | frozenlake_slip
  model  : pqc | pqc_ts (trainable encoding scalings) | k_deg | k_uni | k_prior<sigma> | k_ard | k_oracle
           | k_band (band weights and ridge chosen by marginal likelihood, round 3; see bandkernel.py)
           | k_bandr (ablation: band weights learned, ridge kept at the default)
           a suffix _1k on a PQC model (pqc_1k, pqc_ts_1k) gives it 1000 Adam steps per FQI iteration
           instead of 100 (a 10x larger optimisation budget).

Every run also logs, at each FQI iteration, the held-out regression error of the new estimate against the
Bellman targets it was trained on (computed from the previous estimate on a fixed validation set). This
separates how well each model class *fits the same targets* from how well the resulting policy performs.
"""
import sys, os, json, time
import numpy as np
from envs import (cp_step, cp_reset, cp_uniform, cp_features, cp_evaluate,
                  fl_model, fl_qstar, fl_features)
from models import PQCQ, KernelQ, Adam, pqc_kernel, prior_kernel
from bandkernel import BandKernel

BAND_REFIT = (1, 5, 15, 30)

OUT = 'results/fqi'
LAST_QFUN = None
CFG = {
    'cartpole': dict(gamma=0.99, L=5, nA=2, groups=[(0, 1), (2, 3)], iters=50, m=4000, ridge=1e-2,
                     steps=100, batch=128, lr=0.02, new_per_iter=100, buf=3000),
    'frozenlake': dict(gamma=0.9, L=3, nA=4, groups=[(0,), (1,), (2,), (3,)], iters=40, m=512, ridge=1e-6,
                       steps=60, batch=128, lr=0.02, new_per_iter=40, buf=1500, init_beta_c=(0.1, 0.0)),
}


class CartPole:
    nA = 2

    def __init__(self, gamma):
        self.vmax = 1.0 / (1 - gamma)

    def uniform(self, rng, m):
        s = cp_uniform(rng, m); a = rng.integers(0, 2, m)
        s2, r, t = cp_step(s, a)
        return s, a, r, s2, t

    feat = staticmethod(cp_features)

    def episodes(self, rng, policy, n_steps, eps, persist=False):
        """Collect n_steps transitions from (epsilon-)greedy trajectories, 8 parallel envs.
        With persist=True the environments continue from where the previous call stopped, so
        successive calls form uninterrupted episodes (online RL)."""
        S, A, R, S2, T = [], [], [], [], []
        if persist and getattr(self, '_cur', None) is not None:
            s, t_ep = self._cur
        else:
            s = cp_reset(rng, 8); t_ep = np.zeros(8)
        while sum(len(x) for x in S) < n_steps:
            a = policy(s) if policy is not None else rng.integers(0, 2, 8)
            rnd = rng.random(8) < eps
            a = np.where(rnd, rng.integers(0, 2, 8), a)
            s2, r, term = cp_step(s, a); t_ep += 1
            trunc = t_ep >= 500
            S.append(s); A.append(a); R.append(r); S2.append(s2); T.append(term)
            reset = term | trunc
            if reset.any():
                s2 = s2.copy(); s2[reset] = cp_reset(rng, reset.sum()); t_ep[reset] = 0
            s = s2
        if persist:
            self._cur = (s, t_ep)
        c = lambda v: np.concatenate(v)[:n_steps]
        return c(S), c(A), c(R), c(S2), c(T)

    def evaluate(self, policy, n_eps, seed):
        return cp_evaluate(policy, n_eps, seed)


class FrozenLake:
    nA = 4

    def __init__(self, gamma, slippery):
        self.P, self.Rw, self.term = fl_model(slippery)
        self.qstar = fl_qstar(self.P, self.Rw, self.term, gamma)
        self.vmax = 1.0 / (1 - gamma)

    def _step(self, rng, s, a):
        p = self.P[s, a]
        s2 = (p.cumsum(1) > rng.random(len(s))[:, None]).argmax(1)
        return s2, self.Rw[s, a, s2], self.term[s2]

    def uniform(self, rng, m):
        s = rng.integers(0, 16, m); a = rng.integers(0, 4, m)
        s2, r, t = self._step(rng, s, a)
        t = t | self.term[s]
        r = np.where(self.term[s], 0.0, r)
        return s, a, r, s2, t

    feat = staticmethod(fl_features)

    def episodes(self, rng, policy, n_steps, eps, persist=False):
        S, A, R, S2, T = [], [], [], [], []
        if persist and getattr(self, '_cur', None) is not None:
            s, t_ep = self._cur
        else:
            s = np.zeros(8, int); t_ep = np.zeros(8)
        while sum(len(x) for x in S) < n_steps:
            a = policy(s) if policy is not None else rng.integers(0, 4, 8)
            a = np.where(rng.random(8) < eps, rng.integers(0, 4, 8), a)
            s2, r, term = self._step(rng, s, a); t_ep += 1
            S.append(s); A.append(a); R.append(r); S2.append(s2); T.append(term)
            reset = term | (t_ep >= 100)
            s = np.where(reset, 0, s2); t_ep[reset] = 0
        if persist:
            self._cur = (s, t_ep)
        c = lambda v: np.concatenate(v)[:n_steps]
        return c(S), c(A), c(R), c(S2), c(T)

    def evaluate(self, policy, n_eps, seed):
        rng = np.random.default_rng(seed)
        s = np.zeros(n_eps, int); R = np.zeros(n_eps); alive = np.ones(n_eps, bool)
        for _ in range(100):
            s2, r, term = self._step(rng, s, policy(s))
            R += r * alive; alive &= ~term; s = s2
        return R

    def loss_vs_qstar(self, qfn):
        """The base paper's loss: E_{(s,a) ~ uniform over non-terminal states} |Q* - Q|."""
        s = np.arange(16)[~self.term]
        return float(np.abs(self.qstar[s] - qfn(s)).mean())


ARD_AT = 15
GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def tune_scales(X, A, y, L, nA, ridge, rng, passes=2, n_max=2000):
    """Classical counterpart of a trainable encoding: one shared scaling per input coordinate,
    chosen by coordinate-wise grid search on held-out regression error of the current Bellman
    targets (no access to the quantum model)."""
    idx = rng.permutation(len(X))[:n_max]
    tr, va = idx[: int(0.8 * len(idx))], idx[int(0.8 * len(idx)):]
    sc = np.ones(X.shape[1])

    def err(s):
        kq = KernelQ(lambda P, Q: pqc_kernel(P, Q, np.tile(s, (L, 1))), nA, ridge).fit(X[tr], A[tr], y[tr])
        return np.mean((kq.q(X[va])[np.arange(len(va)), A[va]] - y[va]) ** 2)

    best = err(sc)
    for _ in range(passes):
        for j in range(X.shape[1]):
            for g in GRID:
                s2 = sc.copy(); s2[j] = g
                e = err(s2)
                if e < best - 1e-12:
                    best, sc = e, s2
    return sc


def make_env(name, gamma):
    if name == 'cartpole':
        return CartPole(gamma)
    return FrozenLake(gamma, slippery=(name == 'frozenlake_slip'))


def run(env_name, model, regime, seed, oracle_lam=None, log=True):
    cfg = CFG['cartpole' if env_name == 'cartpole' else 'frozenlake']
    gamma, L, nA = cfg['gamma'], cfg['L'], cfg['nA']
    env = make_env(env_name, gamma)
    V = env.vmax
    rng = np.random.default_rng(seed)
    data_rng = np.random.default_rng(1000 + seed)        # identical data streams across models
    t0 = time.time()
    n_steps = cfg['steps']
    if model.endswith('_1k'):
        n_steps = 1000
    base = model[:-3] if model.endswith('_1k') else model

    # ---------------- model -----------------
    if model.startswith('pqc'):
        pq = PQCQ(L, cfg['groups'], trainable_scaling=(base == 'pqc_ts'))
        p = pq.init(rng); opt = Adam(pq.n_params, cfg['lr'])
        if 'init_beta_c' in cfg:                          # output scale/offset at initialisation
            p[pq.n_lam + pq.n_var:pq.n_lam + pq.n_var + nA] = cfg['init_beta_c'][0]
            p[pq.n_lam + pq.n_var + nA:] = cfg['init_beta_c'][1]
        qfun = lambda s: np.clip(pq.q(p, env.feat(s)), -1, 1) * V
    else:
        if model == 'k_deg':
            kern = lambda A, B: pqc_kernel(A, B, np.ones((L, A.shape[1])))
        elif model == 'k_uni':
            kern = lambda A, B: pqc_kernel(A, B, np.ones((L, A.shape[1])), weights='uniform')
        elif model.startswith('k_prior'):
            sig = float(model[len('k_prior'):])
            kern = lambda A, B: prior_kernel(A, B, L, 1.0, sig)
        elif model == 'k_ard':           # encoding scalings learned classically (see below)
            scales = np.ones(4 if env_name == 'cartpole' else 4)
            kern = lambda A, B: pqc_kernel(A, B, np.tile(scales, (L, 1)))
        elif model in ('k_band', 'k_bandr'):
            kern = BandKernel(4, L)
        elif model == 'k_oracle':
            lam = np.asarray(oracle_lam)
            kern = lambda A, B: pqc_kernel(A, B, lam)
        kq = None
        qfun = lambda s: (np.zeros((len(s), nA)) if kq is None else np.clip(kq.q(env.feat(s)), -1, 1)) * V

    tie_rng = np.random.default_rng(55 + seed)
    kcache = {}
    greedy = lambda s: (qfun(s) + 1e-9 * tie_rng.random((len(s), nA))).argmax(1)   # random tie-breaking
    hist = []
    reg_err = []
    buf = None
    if regime == 'offline':
        buf = env.episodes(data_rng, None, cfg['m'], eps=1.0)
    val = env.uniform(np.random.default_rng(424242), 1000) if regime == 'uniform' else \
        env.episodes(np.random.default_rng(424242), None, 1000, eps=1.0)

    for k in range(cfg['iters']):
        # ---------------- data -----------------
        if regime == 'uniform':
            S, A, R, S2, T = env.uniform(data_rng, cfg['m'])
        elif regime == 'offline':
            S, A, R, S2, T = buf
        else:
            eps = max(0.05, 1.0 - k / (0.6 * cfg['iters']))
            new = env.episodes(data_rng, greedy if k > 0 else None, cfg['new_per_iter'], eps, persist=True)
            buf = new if buf is None else tuple(np.concatenate([b, n])[-cfg['buf']:] for b, n in zip(buf, new))
            S, A, R, S2, T = buf
        # ---------------- targets (clipped previous estimate) -----------------
        y = R + gamma * (~T) * qfun(S2).max(1)
        yn = y / V
        X = env.feat(S)
        vs, va, vr, vs2, vt = val
        yv = (vr + gamma * (~vt) * qfun(vs2).max(1)) / V          # held-out Bellman targets, previous estimate
        # ---------------- regression -----------------
        if model.startswith('pqc'):
            for _ in range(n_steps):
                idx = rng.integers(0, len(X), cfg['batch'])
                _, g = pq.loss_grad(p, X[idx], A[idx], yn[idx])
                p = opt.step(p, g)
        else:
            if model == 'k_ard' and k == ARD_AT:
                scales[:] = tune_scales(X, A, yn, L, nA, cfg['ridge'], np.random.default_rng(seed))
                if log:
                    print('learned encoding scalings', scales, flush=True)
            ridge = cfg['ridge']
            if model in ('k_band', 'k_bandr'):
                if k in BAND_REFIT:
                    kern.fit_weights(X, A, yn, nA, np.random.default_rng(500 + seed + k))
                    kcache.clear()
                if model == 'k_band' and kern.ridge is not None:
                    ridge = kern.ridge
            kq = KernelQ(kern, nA, ridge, cache=kcache if regime == 'offline' else None).fit(X, A, yn)
        reg_err.append(float(np.mean((qfun(vs)[np.arange(len(va)), va] / V - yv) ** 2)))
        if (k + 1) % 10 == 0 or k == cfg['iters'] - 1:
            ret = env.evaluate(greedy, 20, 99)
            # held-out temporal-difference error (normalised), a model-selection signal free of returns
            vs, va, vr, vs2, vt = val
            td = np.mean(np.abs(qfun(vs)[np.arange(len(va)), va] - (vr + gamma * (~vt) * qfun(vs2).max(1)))) / V
            rec = dict(iter=k + 1, ret=float(ret.mean()), td=float(td), t=time.time() - t0)
            if env_name != 'cartpole':
                rec['loss_qstar'] = env.loss_vs_qstar(qfun)
            hist.append(rec)
            if log:
                print(env_name, model, regime, seed, rec, flush=True)

    global LAST_QFUN
    LAST_QFUN = qfun                                     # kept for visualisation scripts
    final = env.evaluate(greedy, 50 if env_name == 'cartpole' else 200, 2024)
    out = dict(env=env_name, model=model, regime=regime, seed=seed, final_return=float(final.mean()),
               hist=hist, time=time.time() - t0, reg_err=reg_err, steps_per_iter=n_steps)
    if env_name != 'cartpole':
        out['loss_qstar'] = env.loss_vs_qstar(qfun)
    # greedy actions and Q-values on a fixed probe set, for model-to-model agreement
    probe = env.uniform(np.random.default_rng(777), 2000)[0] if env_name == 'cartpole' else np.arange(16)
    out['probe_q'] = qfun(probe).tolist()
    if model == 'k_ard':
        out['scales'] = scales.tolist()
    if model in ('k_band', 'k_bandr'):
        out['band_weights'] = kern.history
    if model.startswith('pqc'):
        out['params'] = p.tolist()
        out['lambdas'] = pq.lambdas(p).tolist()
    return out


if __name__ == '__main__':
    env_name, model, regime, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.makedirs(OUT, exist_ok=True)
    f = f'{OUT}/{env_name}_{model}_{regime}_s{seed}.json'
    lam = None
    if model == 'k_oracle':
        lam = json.load(open(f'{OUT}/{env_name}_pqc_ts_{regime}_s{seed}.json'))['lambdas']
    res = run(env_name, model, regime, seed, oracle_lam=lam)
    json.dump(res, open(f, 'w'))
