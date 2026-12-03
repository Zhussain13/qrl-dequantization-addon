"""Trainable data encodings: can a kernel fixed in advance represent a PQC whose encoding scalings were
trained? Random PQC Q-functions with scalings lambda ~ N(1, s_true^2) are regressed with
  * the fixed-encoding PQC kernel (lambda = 1), i.e. the base paper's kernel if training of the
    encoding is ignored,
  * the prior-averaged kernel (closed form, sigma chosen in advance), and
  * the oracle kernel built from the true trained scalings.
Reported: relative test RMSE vs number of training samples (uniform inputs)."""
import json, os
import numpy as np
from models import PQCQ, pqc_kernel, prior_kernel

L, D = 3, 4
NS = [125, 250, 500, 1000, 2000, 4000]
S_TRUE = [0.1, 0.3, 0.6]
SIGMAS = [0.1, 0.3, 0.6]
REPS = 5


def fit_eval(kern, Xtr, ytr, Xte, yte, ridge=1e-6):
    K = kern(Xtr, Xtr)
    al = np.linalg.solve(K + ridge * np.eye(len(Xtr)), ytr)
    pred = kern(Xte, Xtr) @ al
    return float(np.sqrt(np.mean((pred - yte) ** 2)) / np.std(yte))


def main():
    os.makedirs('results', exist_ok=True)
    out = []
    for s_true in S_TRUE:
        for rep in range(REPS):
            rng = np.random.default_rng(100 * rep + int(10 * s_true))
            m = PQCQ(L, [(0, 1), (2, 3)], trainable_scaling=True)
            p = m.init(rng)
            p[:m.n_lam] = 1.0 + s_true * rng.standard_normal(m.n_lam)
            lam = m.lambdas(p)
            Xall = rng.uniform(-np.pi / 2, np.pi / 2, (max(NS) + 1000, D))
            yall = m.q(p, Xall)[:, 0]
            Xte, yte = Xall[-1000:], yall[-1000:]
            for n in NS:
                Xtr, ytr = Xall[:n], yall[:n]
                rec = dict(s_true=s_true, rep=rep, n=n,
                           fixed=fit_eval(lambda A, B: pqc_kernel(A, B, np.ones((L, D))), Xtr, ytr, Xte, yte),
                           oracle=fit_eval(lambda A, B: pqc_kernel(A, B, lam), Xtr, ytr, Xte, yte))
                for sg in SIGMAS:
                    rec[f'prior{sg}'] = fit_eval(lambda A, B: prior_kernel(A, B, L, 1.0, sg), Xtr, ytr, Xte, yte)
                out.append(rec)
                print(rec, flush=True)
    json.dump(out, open('results/realizability.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
