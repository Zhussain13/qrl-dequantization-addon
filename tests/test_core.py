"""Unit tests: simulator vs dense matrices, gradients vs finite differences and parameter shift,
and PQC functions lie in the PQC kernel's RKHS (fixed and trainable encodings)."""
import sys, numpy as np
sys.path.insert(0, 'src')
from qsim import Circuit, z_signs
from models import PQCQ, pqc_kernel

rng = np.random.default_rng(0)
I2 = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])
def kron(*m):
    out = np.eye(1)
    for a in m: out = np.kron(out, a)
    return out
def rot(P, t): return np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * P

# 1. simulator vs dense
ops = [('rx', 0), ('ry', 1), ('rz', 2), ('rx', 3), ('cz_ring', None), ('ry', 0), ('rz', 3), ('rx', 1)]
c = Circuit(4, ops); A = rng.uniform(-3, 3, (5, c.n_rot))
signs = z_signs(4, [(0,), (1, 2), (0, 3)])
E = c.expvals(A, signs)
CZ = np.eye(16)
for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
    d = np.ones(16)
    for i in range(16):
        bits = [(i >> (3 - q)) & 1 for q in range(4)]
        if bits[a] and bits[b]: d[i] = -1
    CZ = np.diag(d) @ CZ
for n in range(5):
    psi = np.zeros(16, complex); psi[0] = 1; g = 0
    for k, q in ops:
        if k == 'cz_ring': psi = CZ @ psi; continue
        P = {'rx': X, 'ry': Y, 'rz': Z}[k]
        mats = [I2] * 4; mats[q] = rot(P, A[n, g]); g += 1
        psi = kron(*mats) @ psi
    for j, grp in enumerate([(0,), (1, 2), (0, 3)]):
        mats = [I2] * 4
        for q in grp: mats[q] = Z
        assert abs(np.real(psi.conj() @ kron(*mats) @ psi) - E[n, j]) < 1e-10
print('simulator matches dense matrices')

# 2. parameter-shift gradient vs finite differences (trainable scalings)
m = PQCQ(3, [(0, 1), (2, 3)], trainable_scaling=True)
p = m.init(rng); p[:m.n_lam] += 0.2 * rng.standard_normal(m.n_lam)
x = rng.uniform(-np.pi, np.pi, (16, 4)); a = rng.integers(0, 2, 16); y = rng.standard_normal(16)
L0, g = m.loss_grad(p, x, a, y)
fd = np.zeros_like(p)
for i in range(len(p)):
    e = np.zeros_like(p); e[i] = 1e-6
    fd[i] = (m.loss_grad(p + e, x, a, y)[0] - m.loss_grad(p - e, x, a, y)[0]) / 2e-6
assert np.max(np.abs(fd - g)) < 1e-6, np.max(np.abs(fd - g))
print('parameter-shift gradients match finite differences')

# 3. realizability: random PQC Q-functions are fitted to ~0 test error by the matching kernel
for ts, L in ((False, 2), (True, 1)):
    m = PQCQ(L, [(0, 1), (2, 3)], trainable_scaling=ts)
    p = m.init(rng)
    if ts: p[:m.n_lam] = rng.uniform(0.5, 2.0, m.n_lam)
    lam = m.lambdas(p)
    Xtr = rng.uniform(-np.pi, np.pi, (3000, 4)); Xte = rng.uniform(-np.pi, np.pi, (500, 4))
    ytr = m.q(p, Xtr)[:, 0]; yte = m.q(p, Xte)[:, 0]
    K = pqc_kernel(Xtr, Xtr, lam)
    al = np.linalg.solve(K + 1e-9 * np.eye(len(Xtr)), ytr)
    err = np.abs(pqc_kernel(Xte, Xtr, lam) @ al - yte).max()
    assert err < 1e-3, err
    print(f'PQC function in kernel RKHS (trainable scaling={ts}): max test error {err:.1e}')

# 5. adjoint gradients equal parameter-shift gradients
c = Circuit(4, ops); A = rng.uniform(-3, 3, (7, c.n_rot)); sg = z_signs(4, [(0, 1), (2,)])
wts = rng.standard_normal((7, 2))
_, dE = c.expvals_and_angle_grads(A, sg)
adj = c.adjoint_grads(A, (wts @ sg.T))
assert np.max(np.abs(adj - np.einsum('bgk,bk->bg', dE, wts))) < 1e-10
print('adjoint gradients match parameter-shift')
