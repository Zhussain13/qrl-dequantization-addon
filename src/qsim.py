"""Batched NumPy state-vector simulator for small parameterised quantum circuits (PQCs),
with exact parameter-shift gradients.

A circuit is a list of operations:
    ('rx'|'ry'|'rz', qubit)  -- rotation exp(-i * angle * P / 2); each consumes one angle
    ('cz_ring', None)        -- CZ on (0,1),(1,2),...,(n-1,0)
Angles are supplied per sample as an array of shape (B, n_rot), in circuit order.
Qubit 0 is the most significant bit of the basis-state index.
"""
import numpy as np


def _rot(kind, th):
    c, s = np.cos(th / 2), np.sin(th / 2)
    U = np.zeros(th.shape + (2, 2), dtype=complex)
    if kind == 'rx':
        U[..., 0, 0] = c; U[..., 1, 1] = c; U[..., 0, 1] = -1j * s; U[..., 1, 0] = -1j * s
    elif kind == 'ry':
        U[..., 0, 0] = c; U[..., 1, 1] = c; U[..., 0, 1] = -s; U[..., 1, 0] = s
    elif kind == 'rz':
        U[..., 0, 0] = np.exp(-0.5j * th); U[..., 1, 1] = np.exp(0.5j * th)
    else:
        raise ValueError(kind)
    return U


def bits(nq):
    idx = np.arange(2 ** nq)
    return (idx[:, None] >> (nq - 1 - np.arange(nq))[None, :]) & 1


def cz_ring_phase(nq):
    b = bits(nq)
    ph = np.ones(2 ** nq)
    pairs = [(i, (i + 1) % nq) for i in range(nq)] if nq > 2 else [(0, 1)]
    for a, c in pairs:
        ph *= np.where((b[:, a] & b[:, c]) == 1, -1.0, 1.0)
    return ph


def z_signs(nq, groups):
    """Diagonal of prod_{q in g} Z_q for every group g -> (2**nq, len(groups))."""
    z = 1.0 - 2.0 * bits(nq)
    return np.stack([np.prod(z[:, list(g)], axis=1) for g in groups], axis=1)


def apply_1q(psi, q, U, nq):
    """Apply per-sample 2x2 gates U (B,2,2) to qubit q of states psi (B, 2**nq)."""
    B = psi.shape[0]
    s = psi.reshape(B, 2 ** q, 2, 2 ** (nq - q - 1))
    s0, s1 = s[:, :, 0, :], s[:, :, 1, :]
    u = U[:, :, :, None, None]
    out = np.empty_like(s)
    out[:, :, 0, :] = u[:, 0, 0] * s0 + u[:, 0, 1] * s1
    out[:, :, 1, :] = u[:, 1, 0] * s0 + u[:, 1, 1] * s1
    return out.reshape(B, -1)


def apply_pauli(psi, q, kind, nq):
    B = psi.shape[0]
    s = psi.reshape(B, 2 ** q, 2, 2 ** (nq - q - 1))
    out = np.empty_like(s)
    if kind == 'rx':
        out[:, :, 0], out[:, :, 1] = s[:, :, 1], s[:, :, 0]
    elif kind == 'ry':
        out[:, :, 0], out[:, :, 1] = -1j * s[:, :, 1], 1j * s[:, :, 0]
    else:
        out[:, :, 0], out[:, :, 1] = s[:, :, 0], -s[:, :, 1]
    return out.reshape(B, -1)


class Circuit:
    def __init__(self, nq, ops):
        self.nq, self.ops = nq, ops
        self.n_rot = sum(1 for k, _ in ops if k != 'cz_ring')
        self.cz = cz_ring_phase(nq)

    def probs(self, angles):
        B = angles.shape[0]
        psi = np.zeros((B, 2 ** self.nq), dtype=complex); psi[:, 0] = 1.0
        g = 0
        for kind, q in self.ops:
            if kind == 'cz_ring':
                psi = psi * self.cz[None]
            else:
                psi = apply_1q(psi, q, _rot(kind, angles[:, g]), self.nq); g += 1
        return np.abs(psi) ** 2

    def expvals(self, angles, signs):
        return self.probs(angles) @ signs

    def _state(self, angles):
        B = angles.shape[0]
        psi = np.zeros((B, 2 ** self.nq), dtype=complex); psi[:, 0] = 1.0
        g = 0
        for kind, q in self.ops:
            if kind == 'cz_ring':
                psi = psi * self.cz[None]
            else:
                psi = apply_1q(psi, q, _rot(kind, angles[:, g]), self.nq); g += 1
        return psi

    def adjoint_grads(self, angles, obs_diag):
        """Gradient of <psi|O_b|psi> w.r.t. every rotation angle, for a per-sample diagonal
        observable O_b given as obs_diag (B, 2**nq). Adjoint method: cost ~3 forward passes.
        Returns (B, n_rot)."""
        psi = self._state(angles)
        lam = obs_diag * psi
        G = self.circ_n = self.n_rot
        grads = np.zeros(angles.shape)
        g = G
        for kind, q in reversed(self.ops):
            if kind == 'cz_ring':
                psi = psi * self.cz[None]; lam = lam * self.cz[None]
                continue
            g -= 1
            # d/dtheta <O> = Im <lam | P | psi>, with psi the state just after this gate
            grads[:, g] = np.imag(np.sum(np.conj(lam) * apply_pauli(psi, q, kind, self.nq), axis=1))
            Ud = np.conj(np.swapaxes(_rot(kind, angles[:, g]), -1, -2))
            psi = apply_1q(psi, q, Ud, self.nq); lam = apply_1q(lam, q, Ud, self.nq)
        return grads

    def expvals_and_angle_grads(self, angles, signs):
        """Returns E (B,k) and dE/dangle (B, n_rot, k) by the parameter-shift rule."""
        B, G = angles.shape
        E = self.expvals(angles, signs)
        sh = np.repeat(angles[None], 2 * G, axis=0)             # (2G, B, G)
        for g in range(G):
            sh[2 * g, :, g] += np.pi / 2
            sh[2 * g + 1, :, g] -= np.pi / 2
        Es = self.expvals(sh.reshape(2 * G * B, G), signs).reshape(G, 2, B, -1)
        dE = 0.5 * (Es[:, 0] - Es[:, 1])                        # (G, B, k)
        return E, np.transpose(dE, (1, 0, 2))
