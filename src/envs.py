"""Batched NumPy environments: CartPole-v1 dynamics and FrozenLake 4x4 (Gym definitions)."""
import numpy as np

# ------------------------------------------------------------------------------------------
# CartPole (Gym CartPole-v1 physics, Euler integration). State: x, x_dot, theta, theta_dot
# ------------------------------------------------------------------------------------------
CP_G, CP_MC, CP_MP, CP_L, CP_F, CP_TAU = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
CP_XLIM, CP_TLIM = 2.4, 12 * 2 * np.pi / 360
# box used for uniform sampling and for scaling observations to angles in [-pi, pi]
CP_BOX = np.array([2.4, 3.0, 0.2095, 3.5])


def cp_step(s, a):
    """s: (B,4), a: (B,) in {0,1}. Returns next state, reward (1 each step), terminal flag."""
    x, xd, th, thd = s.T
    f = np.where(a == 1, CP_F, -CP_F)
    ct, st = np.cos(th), np.sin(th)
    tm = CP_MC + CP_MP; pml = CP_MP * CP_L
    tmp = (f + pml * thd ** 2 * st) / tm
    tha = (CP_G * st - ct * tmp) / (CP_L * (4.0 / 3.0 - CP_MP * ct ** 2 / tm))
    xa = tmp - pml * tha * ct / tm
    x = x + CP_TAU * xd; xd = xd + CP_TAU * xa
    th = th + CP_TAU * thd; thd = thd + CP_TAU * tha
    s2 = np.stack([x, xd, th, thd], 1)
    term = (np.abs(x) > CP_XLIM) | (np.abs(th) > CP_TLIM)
    return s2, np.ones(len(a)), term


def cp_reset(rng, n):
    return rng.uniform(-0.05, 0.05, size=(n, 4))


def cp_uniform(rng, n):
    return rng.uniform(-1, 1, size=(n, 4)) * CP_BOX


def cp_features(s):
    """Map states to encoding angles in [-pi/2, pi/2] (fixed, non-trainable pre-processing)."""
    return np.clip(s / CP_BOX, -1, 1) * (np.pi / 2)


def cp_evaluate(policy_fn, n_eps=50, seed=0, max_steps=500):
    """Greedy evaluation; policy_fn maps states (B,4) -> actions (B,). Returns per-episode returns."""
    rng = np.random.default_rng(seed)
    s = cp_reset(rng, n_eps); alive = np.ones(n_eps, bool); R = np.zeros(n_eps)
    for _ in range(max_steps):
        a = policy_fn(s)
        s2, r, term = cp_step(s, a)
        R += r * alive
        alive &= ~term
        s = s2
        if not alive.any():
            break
    return R


# ------------------------------------------------------------------------------------------
# FrozenLake 4x4 (Gym map); actions 0 left, 1 down, 2 right, 3 up
# ------------------------------------------------------------------------------------------
FL_MAP = ["SFFF", "FHFH", "FFFH", "HFFG"]
FL_N, FL_A = 16, 4


def fl_model(slippery):
    """Transition tensor P[s,a,s'], reward R[s,a,s'], terminal mask."""
    P = np.zeros((16, 4, 16)); Rw = np.zeros((16, 4, 16)); term = np.zeros(16, bool)
    for s in range(16):
        r, c = divmod(s, 4)
        if FL_MAP[r][c] in 'HG':
            term[s] = True
    moves = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
    for s in range(16):
        r, c = divmod(s, 4)
        for a in range(4):
            if term[s]:
                P[s, a, s] = 1.0; continue
            outs = [(a - 1) % 4, a, (a + 1) % 4] if slippery else [a]
            for b in outs:
                dr, dc = moves[b]
                rr, cc = min(max(r + dr, 0), 3), min(max(c + dc, 0), 3)
                s2 = rr * 4 + cc
                P[s, a, s2] += 1.0 / len(outs)
                Rw[s, a, s2] = 1.0 if FL_MAP[rr][cc] == 'G' else 0.0
    return P, Rw, term


def fl_qstar(P, Rw, term, gamma, iters=2000):
    Q = np.zeros((16, 4))
    ER = (P * Rw).sum(-1)
    for _ in range(iters):
        V = np.where(term, 0.0, Q.max(1))
        Q = ER + gamma * P @ V
    Q[term] = 0.0
    return Q


def fl_features(s):
    """Binary encoding of the state index on 4 qubits, as angles pi*b."""
    b = (np.asarray(s)[:, None] >> np.array([3, 2, 1, 0])[None]) & 1
    return np.pi * b.astype(float)
