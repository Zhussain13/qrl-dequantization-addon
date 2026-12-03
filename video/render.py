"""Explainer video (minimal captions) (1080x1080, 30 fps). Every moving element is driven by real data from
this project (video/video_data.json, written by video/prepare.py): the encoding spectra, the
learned Q-surfaces, the sampled datasets, the CartPole rollouts of the trained agents and the
returns of every seed.

Visual language: cyan = quantum agent (PQC), amber = classical kernel surrogate,
rose = mismatch, green = agreement/success. Short captions only.

Usage: python video/render.py [scene ...]   -> video/out/scene_<k>.mp4, then video/out/addon.mp4
"""
import json, os, sys, subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Polygon
from matplotlib.collections import LineCollection

W = H = 1080
FPS = 30
BG = '#0a0f1e'
CYAN, AMBER, ROSE, GREEN, INK, DIM = '#38bdf8', '#f5a524', '#f43f5e', '#34d399', '#e5e7eb', '#334155'
D = json.load(open('video/video_data.json'))
OUT = 'video/out'
os.makedirs(OUT, exist_ok=True)

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])


def reset():
    ax.cla(); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off'); ax.set_facecolor(BG)
    ax.add_patch(Rectangle((0, 0), 1, 1, color=BG, zorder=-10))


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def glow_line(x, y, color, lw=2.5, alpha=1.0, z=3):
    for k, a in ((5.0, 0.06), (3.0, 0.12), (1.8, 0.25)):
        ax.plot(x, y, color=color, lw=lw * k, alpha=a * alpha, solid_capstyle='round', zorder=z)
    ax.plot(x, y, color=color, lw=lw, alpha=alpha, solid_capstyle='round', zorder=z + 0.1)


def glow_dot(x, y, r, color, alpha=1.0, z=4):
    for k, a in ((3.0, 0.07), (2.0, 0.14), (1.4, 0.3)):
        ax.add_patch(Circle((x, y), r * k, color=color, alpha=a * alpha, lw=0, zorder=z))
    ax.add_patch(Circle((x, y), r, color=color, alpha=alpha, lw=0, zorder=z + 0.1))


def caption(text, y, t, t0, t1=99, size=26, color=None, x=0.5, ha='center', weight='normal'):
    """Short on-screen text that fades in at t0 and out at t1."""
    a = seg(t, t0, t0 + 0.5) * (1 - seg(t, t1, t1 + 0.4))
    if a > 0:
        ax.text(x, y, text, color=color or INK, alpha=a, fontsize=size, ha=ha, va='center',
                fontweight=weight, family='DejaVu Sans', zorder=40)


def tag(text, x, y, t, t0, color, size=17, ha='center', t1=99):
    caption(text, y, t, t0, t1, size=size, color=color, x=x, ha=ha)


def cartpole(cx, cy, scale, x, th, color, alpha=1.0, force=0):
    """Cart at screen position cx + x*scale, pole angle th (rad)."""
    ax.plot([cx - 0.42 * scale * 2.6, cx + 0.42 * scale * 2.6], [cy - 0.012, cy - 0.012], color=DIM, lw=2, zorder=2)
    px = cx + x * scale
    ax.add_patch(FancyBboxPatch((px - 0.05, cy - 0.006), 0.10, 0.04, boxstyle='round,pad=0.006,rounding_size=0.01',
                                fc=color, ec='none', alpha=alpha, zorder=5))
    for wx in (px - 0.03, px + 0.03):
        ax.add_patch(Circle((wx, cy - 0.008), 0.008, color='#94a3b8', alpha=alpha, zorder=6))
    L = 0.22
    tx, ty = px + L * np.sin(th), cy + 0.034 + L * np.cos(th)
    glow_line([px, tx], [cy + 0.034, ty], INK, lw=3.2, alpha=alpha, z=6)
    glow_dot(tx, ty, 0.012, color, alpha, z=7)
    if force:
        d = 0.075 * force
        ax.annotate('', xy=(px + d + 0.06 * np.sign(force), cy + 0.014), xytext=(px + 0.06 * np.sign(force), cy + 0.014),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=2.2, alpha=0.8 * alpha), zorder=4)


def circuit(cx, cy, w, h, t, alpha=1.0, gates_lam=None):
    """Four qubit wires with rotation gates and travelling pulses."""
    ys = cy + h * (np.arange(4) - 1.5) / 3
    for q, y in enumerate(ys):
        ax.plot([cx - w / 2, cx + w / 2], [y, y], color=CYAN, lw=1.6, alpha=0.45 * alpha, zorder=3)
        for g in range(5):
            gx = cx - w / 2 + w * (g + 0.6) / 5.4
            ang = t * (1.2 + 0.3 * q) + g
            ax.add_patch(FancyBboxPatch((gx - 0.018, y - 0.018), 0.036, 0.036,
                                        boxstyle='round,pad=0.002,rounding_size=0.008',
                                        fc=BG, ec=CYAN, lw=1.6, alpha=alpha, zorder=4))
            ax.plot([gx, gx + 0.013 * np.cos(ang)], [y, y + 0.013 * np.sin(ang)], color=CYAN, lw=2, alpha=alpha, zorder=5)
        p = ((t * 0.35 + q * 0.17) % 1.0)
        glow_dot(cx - w / 2 + w * p, y, 0.006, INK, alpha * 0.9, z=6)
    for g in range(5):                               # entangling rungs
        gx = cx - w / 2 + w * (g + 1.05) / 5.4
        ax.plot([gx, gx], [ys[0], ys[-1]], color=CYAN, lw=1.0, alpha=0.3 * alpha, zorder=3)
        for y in ys:
            ax.add_patch(Circle((gx, y), 0.005, color=CYAN, alpha=0.7 * alpha, zorder=4))


def heat(img, x0, y0, w, h, cmap, alpha=1.0, vlim=None):
    v = vlim if vlim is not None else np.abs(img).max() + 1e-9
    ax.imshow(img, extent=(x0, x0 + w, y0, y0 + h), origin='lower', cmap=cmap, vmin=-v, vmax=v,
              alpha=alpha, zorder=2, interpolation='bilinear', aspect='auto')
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0,rounding_size=0.01', fc='none',
                                ec=DIM, lw=1.2, zorder=3))


from matplotlib.colors import LinearSegmentedColormap
CM_Q = LinearSegmentedColormap.from_list('q', ['#0b3b5c', BG, CYAN])
CM_K = LinearSegmentedColormap.from_list('k', ['#5c3a0b', BG, AMBER])
CM_E = LinearSegmentedColormap.from_list('e', [ROSE, BG, ROSE])


# ----------------------------------------------------------------------------------------- scenes
def scene1(t):
    """A quantum circuit drives a cart-pole (real rollout of the trained quantum agent)."""
    reset()
    a = seg(t, 0, 1.0)
    circuit(0.5, 0.74, 0.66, 0.24, t, alpha=a)
    tr = D['rollout_intro']
    i = min(int(t * FPS), len(tr['x']) - 1)
    # control pulse from circuit to cart
    k = (t * 1.5) % 1
    ys = np.linspace(0.60, 0.48, 30)
    glow_line(np.full(30, 0.5), ys, CYAN, lw=1.2, alpha=0.25 * a)
    glow_dot(0.5, 0.60 - 0.12 * k, 0.008, CYAN, a)
    cartpole(0.5, 0.18, 0.13, tr['x'][i], tr['th'][i], CYAN, alpha=a, force=(1 if tr['a'][i] else -1))
    caption('A quantum agent learns to balance a pole', 0.94, t, 0.4, size=30, weight='bold')
    tag('4-qubit quantum circuit', 0.3, 0.585, t, 1.2, CYAN, size=19)
    tag('decides: push left or right', 0.70, 0.53, t, 2.2, INK, size=17)


def scene2(t):
    """The circuit's output is a finite sum of waves (its frequency spectrum); a classical kernel
    rebuilds the same function from bumps on sampled points."""
    reset()
    xs = np.linspace(-1, 1, 400)
    sl = D['slice']
    f = np.interp(xs, np.linspace(-1, 1, len(sl['q'])), sl['q'])
    f = (f - f.mean()) / (np.abs(f - f.mean()).max() + 1e-9)
    X = 0.1 + 0.8 * (xs + 1) / 2
    caption("Its output is just a few waves added up", 0.965, t, 0.3, 4.3, size=27, weight='bold')
    caption('A classical kernel rebuilds it from simple bumps', 0.965, t, 4.6, size=26, weight='bold')
    tag('quantum output', 0.9, 0.42, t, 3.0, CYAN, size=19, ha='right')
    tag('classical copy', 0.9, 0.18, t, 5.2, AMBER, size=19, ha='right')
    tag('sample points', 0.1, 0.12, t, 5.2, AMBER, size=16, ha='left')
    # 1) orb + waves emerging
    a1 = seg(t, 0, 1.2)
    glow_dot(0.5, 0.86, 0.03 + 0.004 * np.sin(6 * t), CYAN, a1)
    comps = sl['components']                          # list of (freq, amp, phase)
    n = len(comps)
    for j, (fr, am, ph) in enumerate(comps):
        aj = seg(t, 0.6 + 0.25 * j, 1.4 + 0.25 * j) * (1 - 0.6 * seg(t, 4.2, 5.2))
        yb = 0.74 - j * 0.042
        wave = yb + 0.016 * np.cos(fr * np.pi / 2 * xs + ph + 2 * t * (j % 2 * 2 - 1) * 0)
        ax.plot(X, wave, color=CYAN, lw=1.4, alpha=0.75 * aj, zorder=3)
    # 2) waves fold into the function
    base = 0.32
    a2 = seg(t, 2.6, 4.0)
    if a2 > 0:
        glow_line(X, base + 0.12 * f * a2, CYAN, lw=2.6, alpha=a2)
    # 3) amber bumps on sampled points, their sum converges onto the cyan curve
    a3 = seg(t, 4.5, 5.3)
    if a3 > 0:
        pts = np.array(sl['kernel_pts']); wts = np.array(sl['kernel_w'])
        kern = lambda u, v: np.cos((u - v) * np.pi / 4) ** 10
        full = sum(w_ * kern(xs, p_) for p_, w_ in zip(pts, wts))
        sc = 1.0 / (np.abs(full).max() + 1e-9)
        nshow = max(1, int(np.clip((t - 4.5) / 2.5, 0, 1) * len(pts)))
        recon = np.zeros_like(xs)
        for p_, w_ in zip(pts[:nshow], wts[:nshow]):
            bmp = w_ * kern(xs, p_) * sc
            recon += bmp
            ax.plot(X, base + 0.12 * np.clip(bmp, -1.2, 1.2), color=AMBER, lw=0.9, alpha=0.35 * a3, zorder=2)
            glow_dot(0.1 + 0.8 * (p_ + 1) / 2, base - 0.17, 0.004, AMBER, a3, z=3)
        glow_line(X, base + 0.12 * np.clip(recon, -1.3, 1.3), AMBER, lw=2.0, alpha=a3, z=4)
        if t > 7.6:
            glow_dot(0.5, 0.86, 0.03, GREEN, seg(t, 7.6, 8.3) * 0.8)
            tag('same curve, no quantum computer', 0.5, 0.06, t, 7.6, GREEN, size=22)


def scene3(t):
    """Where the data comes from: uniform samples (the base paper's setting) vs correlated
    trajectories; the kernel's decision surface forms from each, next to the quantum agent's."""
    reset()
    caption('Their proof assumes ideal data. I tested real data.', 0.95, t, 0.3, size=25, weight='bold')
    tag("ideal: uniform samples", 0.26, 0.86, t, 0.6, INK, size=19)
    tag('real: agent trajectories', 0.74, 0.86, t, 0.6, INK, size=19)
    tag('what the classical kernel learns', 0.5, 0.375, t, 3.2, AMBER, size=17, t1=5.0)
    tag("what the quantum agent learns", 0.5, 0.365, t, 5.4, CYAN, size=17)
    U = np.array(D['data_uniform']); T = np.array(D['data_traj'])
    boxes = [(0.06, 0.40), (0.54, 0.40)]
    w = h = 0.40
    for (x0, y0), P, surf in ((boxes[0], U, 'surf_k_uniform'), (boxes[1], T, 'surf_k_offline')):
        n = int(np.clip(t / 3.0, 0, 1) * len(P))
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0,rounding_size=0.01', fc='none',
                                    ec=DIM, lw=1.2, zorder=3))
        a = seg(t, 3.0, 5.0)
        if a > 0:
            heat(np.array(D[surf]), x0, y0, w, h, CM_K, alpha=a)
        if P is T:
            # trajectories drawn as connected paths
            segs = np.array(D['traj_breaks'])
            pts = np.c_[x0 + w * (P[:n, 0] + 1) / 2, y0 + h * (P[:n, 1] + 1) / 2]
            for s0, s1 in zip(segs[:-1], segs[1:]):
                s1 = min(s1, n)
                if s1 - s0 > 1:
                    ax.plot(pts[s0:s1, 0], pts[s0:s1, 1], color=INK, lw=0.8, alpha=0.55 * (1 - 0.6 * a), zorder=4)
        ax.scatter(x0 + w * (P[:n, 0] + 1) / 2, y0 + h * (P[:n, 1] + 1) / 2, s=5, color=INK,
                   alpha=0.7 * (1 - 0.6 * a), lw=0, zorder=5)
    # the quantum agent's own surface below, and agreement pulses
    b = seg(t, 5.2, 6.4)
    if b > 0:
        heat(np.array(D['surf_pqc']), 0.30, 0.04, 0.40, 0.30, CM_Q, alpha=b)
        for (x0, _), good in zip(boxes, D['agree_flags']):
            col = '#94a3b8'
            yy = np.linspace(0.40, 0.34, 20)
            xx = np.linspace(x0 + w / 2, 0.5, 20)
            glow_line(xx, yy, col, lw=1.5, alpha=b * 0.8)


def scene4(t):
    """Trainable encodings: during training the quantum agent's frequency comb slides off the integer
    grid, while the classical kernel keeps its fixed comb. The spectra no longer match (rose), yet
    both agents still balance the pole (real rollouts): the mismatch does not decide performance."""
    reset()
    caption('Trainable encoding: the quantum spectrum shifts', 0.96, t, 0.3, 7.0, size=27, weight='bold')
    caption('...yet the fixed classical kernel still keeps up', 0.96, t, 7.3, size=27, weight='bold')
    tag('quantum frequencies (they move in training)', 0.05, 0.89, t, 0.8, CYAN, size=18, ha='left', t1=6.9)
    tag('classical kernel frequencies (fixed)', 0.05, 0.50, t, 0.8, AMBER, size=18, ha='left')
    tag('mismatch', 0.95, 0.66, t, 3.0, ROSE, size=17, ha='right', t1=7.2)
    tag('quantum agent', 0.28, 0.06, t, 4.0, CYAN, size=19)
    tag('classical kernel', 0.72, 0.06, t, 4.0, AMBER, size=19)
    fx = lambda f: 0.5 + f / 14.0
    fixed = D['comb_fixed']['pairs']; trained = D['comb_trained']['pairs']
    m = seg(t, 0.8, 3.6)
    for (f0, w0), (f1, w1) in zip(fixed, trained):
        f = (1 - m) * f0 + m * f1
        x = fx(f)
        if 0.03 < x < 0.97:
            glow_line([x, x], [0.70, 0.70 + 0.22 * w0], CYAN, lw=1.8, alpha=0.85)
    ax.plot([0.03, 0.97], [0.70, 0.70], color=DIM, lw=1.2)
    for f0, w0 in fixed:
        x = fx(f0)
        if 0.03 < x < 0.97:
            glow_line([x, x], [0.62, 0.62 - 0.16 * w0], AMBER, lw=1.8, alpha=0.85)
    ax.plot([0.03, 0.97], [0.62, 0.62], color=DIM, lw=1.2)
    g = seg(t, 2.6, 3.8) * (1 - seg(t, 7.2, 8.4))
    if g > 0:
        ax.add_patch(Rectangle((0.03, 0.635), 0.94, 0.055, color=ROSE, alpha=0.28 * g, lw=0, zorder=1))
        for k in range(18):
            rng = np.random.default_rng(k)
            glow_dot(rng.uniform(0.05, 0.95), 0.64 + 0.045 * ((rng.uniform() + 0.4 * t) % 1), 0.003, ROSE, 0.8 * g, z=2)
    b = seg(t, 3.8, 4.6)
    if b > 0:
        for cx, key, col in ((0.28, 'rollout_pqc_ts', CYAN), (0.72, 'rollout_kernel', AMBER)):
            tr = D[key]
            i = min(int((t - 3.8) * FPS * 1.5), len(tr['x']) - 1)
            cartpole(cx, 0.16, 0.06, tr['x'][i], tr['th'][i], col, alpha=b, force=(1 if tr['a'][i] else -1))
    gg = seg(t, 7.6, 8.6)
    if gg > 0:
        ax.add_patch(Rectangle((0.03, 0.635), 0.94, 0.055, color=GREEN, alpha=0.16 * gg, lw=0, zorder=1))


def scene5(t):
    """Live results: the quantum agent and its classical stand-in balancing side by side (real
    trained policies), then every seed's return rising into place for each data regime."""
    reset()
    a = seg(t, 0, 0.8)
    for cx, key, col in ((0.27, 'rollout_pqc', CYAN), (0.73, 'rollout_kernel', AMBER)):
        tr = D[key]
        i = min(int(t * FPS), len(tr['x']) - 1)
        cartpole(cx, 0.66, 0.08, tr['x'][i], tr['th'][i], col, alpha=a, force=(1 if tr['a'][i] else -1))
        # step counter as a growing arc (no digits)
        frac = i / 500.0
        th = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi * frac, 100)
        glow_line(cx + 0.045 * np.cos(th), 0.93 + 0.045 * np.sin(th), col, lw=2.0, alpha=a)
    caption('Head to head: who balances longer?', 0.55, t, 0.3, size=26, weight='bold')
    tag('quantum agent', 0.27, 0.605, t, 0.5, CYAN, size=21)
    tag('classical kernel', 0.73, 0.605, t, 0.5, AMBER, size=21)
    caption('Average steps balanced (max 500), 5 runs each', 0.513, t, 4.0, size=18, color='#94a3b8')
    # returns per regime: groups of dots (5 seeds), cyan = quantum, amber = kernel
    b = seg(t, 4.0, 6.5)
    R = D['returns']                                     # {regime: {'q': [...], 'k': [...]}}
    regs = list(R)
    base, top = 0.075, 0.44
    ax.plot([0.06, 0.94], [base, base], color=DIM, lw=1.2)
    ax.plot([0.06, 0.94], [top, top], color=DIM, lw=0.8, ls=(0, (2, 4)))
    names = {'uniform': 'uniform data', 'offline': 'fixed dataset', 'online': 'online replay'}
    for gi, rg in enumerate(regs):
        tag(names[rg], 0.17 + gi * 0.30, 0.04, t, 4.2, INK, size=19)
    w4 = seg(t, 7.2, 7.8)
    if w4 > 0:
        ax.add_patch(FancyBboxPatch((0.075, 0.075), 0.19, 0.39, boxstyle='round,pad=0,rounding_size=0.015',
                                    fc='none', ec=GREEN, lw=2, alpha=w4, zorder=8))
        tag('4x better', 0.17, 0.445, t, 7.2, GREEN, size=19)
    for gi, rg in enumerate(regs):
        gx = 0.12 + gi * 0.30
        for side, key, col in ((0, 'q', CYAN), (1, 'k', AMBER)):
            vals = np.array(R[rg][key]) / 500.0
            for si, v in enumerate(vals):
                x = gx + side * 0.10 + (si - 2) * 0.012
                y = base + (top - base) * v * b
                glow_dot(x, y, 0.006, col, alpha=b)
            mu = vals.mean() * b
            ax.plot([gx + side * 0.10 - 0.035, gx + side * 0.10 + 0.035], [base + (top - base) * mu] * 2,
                    color=col, lw=3, alpha=b, zorder=6)
            if b > 0.05:
                ax.text(gx + side * 0.10, base + (top - base) * mu + 0.022, f'{mu * 500:.0f}', color=col,
                        fontsize=17, fontweight='bold', ha='center', va='bottom', alpha=b, zorder=7)


def scene6(t):
    """The quantum orb and its amber shadow drift together and merge."""
    reset()
    d = 0.18 * (1 - seg(t, 0.2, 2.2))
    glow_dot(0.5 - d, 0.5, 0.06, CYAN, 1 - 0.5 * seg(t, 2.0, 2.6))
    glow_dot(0.5 + d, 0.5, 0.06, AMBER, 0.8)
    if t > 2.2:
        glow_dot(0.5, 0.5, 0.06 + 0.02 * seg(t, 2.2, 3.0), GREEN, seg(t, 2.2, 2.8))
    caption('Same task. No quantum computer needed.', 0.28, t, 2.6, size=28, weight='bold')
    fade = 0.0
    ax.add_patch(Rectangle((0, 0), 1, 1, color=BG, alpha=fade, zorder=50))


def scene0(t):
    """Opening question."""
    reset()
    d = 0.16 + 0.015 * np.sin(2.2 * t)
    a = seg(t, 0.2, 1.0)
    glow_dot(0.5 - d, 0.56, 0.055, CYAN, a)
    glow_dot(0.5 + d, 0.56, 0.055, AMBER, a)
    tag('quantum agent', 0.5 - d, 0.45, t, 0.8, CYAN, size=19)
    tag('classical algorithm', 0.5 + d, 0.45, t, 0.8, AMBER, size=19)
    caption('vs', 0.56, t, 1.0, size=30, color='#94a3b8', weight='bold')
    caption('Can a classical algorithm', 0.83, t, 0.4, size=38, weight='bold')
    caption('replace a quantum AI agent?', 0.76, t, 0.6, size=38, weight='bold')
    caption('Putting a 2026 dequantization result to the test', 0.30, t, 1.6, size=21, color='#94a3b8')
    caption('Rodriguez-Grasa, Jerbi, Sanz & Sweke  (arXiv:2609.16266)', 0.25, t, 1.9, size=16, color='#64748b')


def scene7(t):
    """Findings card."""
    reset()
    caption('What I found', 0.86, t, 0.2, size=36, weight='bold')
    rows = [('In the paper\'s own setting, the classical kernel', 'scored ~4x higher than the quantum agent  (p = 0.007)'),
            ('With real online RL data,', 'a classical kernel still came out ahead  (262 vs 116, p = 0.003)'),
            ('Trainable quantum encodings shift the spectrum,', 'but a fixed classical kernel still keeps up')]
    for i, (l1, l2) in enumerate(rows):
        y = 0.70 - i * 0.15; t0 = 0.8 + i * 1.3
        a = seg(t, t0, t0 + 0.5)
        if a > 0:
            ax.plot([0.10, 0.12, 0.155], [y + 0.0, y - 0.022, y + 0.03], color=GREEN, lw=5, alpha=a,
                    solid_capstyle='round', solid_joinstyle='round', zorder=5)
        caption(l1, y + 0.015, t, t0 + 0.1, size=21, x=0.19, ha='left', weight='bold')
        caption(l2, y - 0.03, t, t0 + 0.2, size=19, x=0.19, ha='left', color='#cbd5e1')
    caption('Code, data and full results', 0.20, t, 5.0, size=19, color='#94a3b8')
    caption('github.com/Zhussain13/qrl-dequantization-addon', 0.15, t, 5.2, size=22, color=CYAN, weight='bold')
    caption('Shaik Mohammed Zaheed Hussain', 0.07, t, 5.6, size=17, color='#64748b')


def progress(k):
    """Small chapter dots at the bottom edge for the five story scenes."""
    if 1 <= k <= 5:
        for j in range(5):
            on = j == k - 1
            ax.add_patch(Circle((0.44 + 0.03 * j, 0.007 + 0.004), 0.006 if on else 0.004,
                                color=INK if on else DIM, zorder=45))


SCENES = [(scene0, 4.5), (scene1, 7.0), (scene2, 9.0), (scene3, 8.0), (scene4, 9.5), (scene5, 11.0), (scene6, 4.0), (scene7, 8.5)]


def fade_mask(t, dur):
    """Fade in from and out to background at scene boundaries (0.4 s)."""
    return min(1.0, t / 0.4, (dur - t) / 0.4)


def render(k):
    fn, dur = SCENES[k]
    tmp = f'{OUT}/scene_{k}.tmp.mp4'
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{W}x{H}',
           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(dur * FPS)
    for i in range(n):
        t = i / FPS
        fn(t); progress(k)
        f = fade_mask(t, dur)
        if f < 1:
            ax.add_patch(Rectangle((0, 0), 1, 1, color=BG, alpha=1 - f, zorder=60))
        fig.canvas.draw()
        p.stdin.write(bytes(fig.canvas.buffer_rgba()))
    p.stdin.close()
    if p.wait() == 0:
        os.replace(tmp, f'{OUT}/scene_{k}.mp4')


def still(k, t, path):
    fn, _ = SCENES[k]
    fn(t); progress(k); fig.savefig(path, facecolor=BG)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'stills':
        for k, (fn, dur) in enumerate(SCENES):
            for frac in (0.5, 0.9):
                still(k, dur * frac, f'{OUT}/still_{k}_{int(frac * 100)}.png')
        sys.exit()
    ks = [int(a) for a in sys.argv[1:]] or range(len(SCENES))
    for k in ks:
        render(k); print('scene', k, 'done', flush=True)
    with open(f'{OUT}/list.txt', 'w') as fh:
        for k in range(len(SCENES)):
            fh.write(f"file 'scene_{k}.mp4'\n")
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', f'{OUT}/list.txt',
                    '-c', 'copy', f'{OUT}/addon.mp4'], check=True)
    print('video done')
