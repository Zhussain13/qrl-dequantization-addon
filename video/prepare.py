"""Collects the real data that drives the explainer video into video/video_data.json."""
import json, sys, itertools
import numpy as np
sys.path.insert(0, 'src')
import fqi
from envs import cp_step, cp_reset, cp_uniform, cp_features, CP_BOX, CP_XLIM, CP_TLIM
from models import PQCQ

R = 'results/fqi'
CFG = fqi.CFG['cartpole']
L = CFG['L']


def load(model, regime, seed):
    return json.load(open(f'{R}/cartpole_{model}_{regime}_s{seed}.json'))


def median_seed(model, regime):
    rs = {s: load(model, regime, s)['final_return'] for s in range(5)}
    order = sorted(rs, key=rs.get)
    return order[2]


def pqc_qfun(model, regime, seed):
    d = load(model, regime, seed)
    pq = PQCQ(L, CFG['groups'], trainable_scaling=(model == 'pqc_ts'))
    p = np.array(d['params'])
    return lambda s: np.clip(pq.q(p, cp_features(s)), -1, 1)


def kernel_qfun(model, regime, seed):
    fqi.run('cartpole', model, regime, seed, log=False)
    return fqi.LAST_QFUN


def rollout(qfun, seed, steps=320, fall=18):
    """Episodes back to back; after a failure the pole keeps falling for a few frames, then resets."""
    rng = np.random.default_rng(seed)
    s = cp_reset(rng, 1); X, TH, A = [], [], []
    k = 0
    while len(X) < steps:
        a = qfun(s).argmax(1)
        X.append(float(s[0, 0])); TH.append(float(s[0, 2])); A.append(int(a[0]))
        s, _, term = cp_step(s, a)
        if term[0]:
            th0, x0 = s[0, 2], s[0, 0]
            for j in range(fall):
                X.append(float(np.clip(x0, -CP_XLIM, CP_XLIM))); TH.append(float(np.sign(th0) * min(abs(th0) + 0.09 * j ** 1.3, 1.5)))
                A.append(A[-1])
            s = cp_reset(rng, 1)
    return dict(x=[x / CP_XLIM * 2.4 / 2.4 for x in X][:steps], th=TH[:steps], a=A[:steps])


def surface(qfun, n=64):
    th = np.linspace(-1, 1, n) * CP_BOX[2]; thd = np.linspace(-1, 1, n) * CP_BOX[3] * 0.6
    G = np.array([[0.0, 0.0, a, b] for b in thd for a in th])
    q = qfun(G)
    adv = (q[:, 1] - q[:, 0]).reshape(n, n)
    return (adv / (np.abs(adv).max() + 1e-12)).tolist()


def comb(lams, scale_only=None):
    """All 3^L frequency combinations sum_l eps_l lambda_l with degeneracy weights."""
    pairs = []
    for eps in itertools.product([-1, 0, 1], repeat=L):
        w = np.prod([0.5 if e == 0 else 0.25 for e in eps])
        f = sum(e * l for e, l in zip(eps, lams))
        pairs.append((float(f), float(w / 0.5 ** L)))
    return pairs


def main():
    out = {}
    # ---- quantum agent (fixed encoding, uniform regime) and its kernel stand-in, median seeds
    sq, sk = median_seed('pqc', 'uniform'), median_seed('k_deg', 'uniform')
    q_pqc = pqc_qfun('pqc', 'uniform', sq)
    best = max(range(5), key=lambda s: load('pqc', 'uniform', s)['final_return'])
    out['rollout_intro'] = rollout(pqc_qfun('pqc', 'uniform', best), 11)
    out['rollout_pqc'] = rollout(q_pqc, 3)
    q_k = kernel_qfun('k_deg', 'uniform', sk)
    out['rollout_kernel'] = rollout(q_k, 3)
    out['surf_pqc'] = surface(q_pqc)
    out['surf_k_uniform'] = surface(q_k)
    q_ko = kernel_qfun('k_deg', 'offline', median_seed('k_deg', 'offline'))
    out['surf_k_offline'] = surface(q_ko)
    out['seeds'] = dict(pqc=sq, k_deg=sk, intro=best)

    # ---- 1-D slice of the quantum Q-advantage along the pole angle, and its Fourier components
    u = np.linspace(-np.pi / 2, np.pi / 2, 200)
    S = np.zeros((200, 4)); S[:, 2] = u / (np.pi / 2) * CP_BOX[2]
    qq = q_pqc(S); f = qq[:, 1] - qq[:, 0]
    B = np.column_stack([np.ones_like(u)] + [g(k * u) for k in range(1, L + 1) for g in (np.cos, np.sin)])
    c, *_ = np.linalg.lstsq(B, f, rcond=None)
    comps = []
    for k in range(1, L + 1):
        a, b = c[2 * k - 1], c[2 * k]
        comps.append((k, float(np.hypot(a, b)), float(np.arctan2(-b, a))))
    xs = np.linspace(-1, 1, 200)
    fn = (f - f.mean()) / (np.abs(f - f.mean()).max() + 1e-12)
    pts = np.linspace(-0.95, 0.95, 24)
    kern = lambda a_, b_: np.cos((a_[:, None] - b_[None]) * np.pi / 4) ** 10
    yp = np.interp(pts, xs, fn)
    w = np.linalg.solve(kern(pts, pts) + 1e-2 * np.eye(len(pts)), yp)
    out['slice'] = dict(q=fn.tolist(), components=comps, kernel_pts=pts.tolist(), kernel_w=w.tolist())

    # ---- data regimes (pole angle, angular velocity), normalised to [-1, 1]
    rng = np.random.default_rng(5)
    Us = cp_uniform(rng, 700)
    out['data_uniform'] = np.c_[Us[:, 2] / CP_BOX[2], np.clip(Us[:, 3] / (CP_BOX[3] * 0.6), -1, 1)].tolist()
    env = fqi.CartPole(0.99)
    S_, A_, R_, S2_, T_ = env.episodes(np.random.default_rng(1005), None, 700, eps=1.0)
    out['data_traj'] = np.c_[np.clip(S_[:, 2] / CP_BOX[2], -1, 1), np.clip(S_[:, 3] / (CP_BOX[3] * 0.6), -1, 1)].tolist()
    # episodes are interleaved over 8 parallel environments; order points by environment
    idx = np.arange(len(S_)); env_id = idx % 8
    order = np.lexsort((idx, env_id))
    out['data_traj'] = np.array(out['data_traj'])[order].tolist()
    brk = [0]; e_sorted = env_id[order]; T_sorted = T_[order]
    for i in range(1, len(order)):
        if e_sorted[i] != e_sorted[i - 1] or T_sorted[i - 1]:
            brk.append(i)
    brk.append(len(order))
    out['traj_breaks'] = brk

    s = json.load(open('results/summary.json'))
    ag = s['cartpole_action_agreement']
    out['agree_flags'] = [ag.get('k_deg vs pqc | uniform', [0])[0] > 0.75, ag.get('k_deg vs pqc | offline', [0])[0] > 0.75]

    # ---- frequency combs for the pole-angle input: fixed, trained (quantum), learned (classical)
    st = median_seed('pqc_ts', 'uniform')
    lam_q = np.array(load('pqc_ts', 'uniform', st)['lambdas'])[:, 2]
    out['comb_fixed'] = dict(pairs=comb(np.ones(L)))
    out['comb_trained'] = dict(pairs=comb(lam_q))
    out['rollout_pqc_ts'] = rollout(pqc_qfun('pqc_ts', 'uniform', st), 7)
    out['seeds']['pqc_ts'] = st

    out['returns'] = {r: dict(q=s['cartpole'][r]['pqc']['returns'], k=s['cartpole'][r]['k_deg']['returns'])
                      for r in ('uniform', 'offline', 'online')}
    json.dump(out, open('video/video_data.json', 'w'))
    print('video data written; seeds', out['seeds'])


if __name__ == '__main__':
    main()
