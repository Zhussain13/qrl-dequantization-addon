"""Explainer video (minimal captions) (1080x1080, 30 fps). Every moving element is driven by real data from
this project (video/video_data.json, written by video/prepare.py): the encoding spectra, the
learned Q-surfaces, the sampled datasets, the CartPole rollouts of the trained agents and the
returns of every seed.

Visual language: cyan = quantum agent (PQC), amber = classical kernel surrogate,
rose = mismatch, green = agreement/success. Short captions only.

Usage: python video/render.py [scene ...]   -> video/out/scene_<k>.mp4, then video/out/addon.mp4
       python video/render.py stills        -> two stills per scene for checking
Scenes 0-6 tell round 1; scenes 7-11 of the list add rounds 2 and 3 (data from results/summary_round*.json).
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
    caption('Putting a 2026 dequantization result to the test, in three rounds', 0.30, t, 1.6, size=21, color='#94a3b8')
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



# ----------------------------------------------------------------------------------------- rounds 2 and 3
# Data for these scenes is read straight from the experiment summaries (results/summary_round2.json and
# results/summary_round3.json, plus the per-run scaling files for the learned weights).
from math import comb
R2 = json.load(open('results/summary_round2.json'))
R3 = json.load(open('results/summary_round3.json'))


def _learned_mass(d=12, teacher='pqc'):
    import glob
    pre = '' if teacher == 'pqc' else 'mlp_'
    a0, out = 3 / 8, []
    for f in sorted(glob.glob(f'results/scaling/{pre}k_band_d{d}_m4000_s*.json')):
        th = np.array(json.load(open(f))['weights'][-1]['theta'])
        m = np.array([th[k] * a0 ** (d - k) * comb(d, k) * (1 - a0) ** k for k in range(d + 1)])
        out.append(m / m.sum())
    deg = np.array([a0 ** (d - k) * comb(d, k) * (1 - a0) ** k for k in range(d + 1)])
    return deg, np.mean(out, 0)


DEG12, LEARN12 = _learned_mass()


def chip(text, t, t0=0.0, t1=99, color='#94a3b8', x=0.035, y=0.935):
    a = seg(t, t0, t0 + 0.4) * (1 - seg(t, t1, t1 + 0.3))
    if a > 0:
        ax.add_patch(FancyBboxPatch((x, y), 0.15, 0.04, boxstyle='round,pad=0.004,rounding_size=0.02',
                                    fc='none', ec=color, lw=1.4, alpha=a, zorder=44))
        ax.text(x + 0.075, y + 0.02, text, color=color, alpha=a, fontsize=15, ha='center', va='center',
                fontweight='bold', family='DejaVu Sans', zorder=45)


def scene8(t):
    """Round 2: the quantum agent gets 10x more training; returns over 10 seeds."""
    reset(); chip('ROUND 2', t, 0.1, color=GREEN)
    caption('Was it a fair fight?', 0.86, t, 0.3, 3.4, size=34, weight='bold')
    caption('I gave the quantum agent 10x more training', 0.86, t, 3.7, size=29, weight='bold')
    U = R2['cartpole']['uniform']
    rows = [('Quantum, 100 steps', U['pqc'], '#1e6f95', 1.0), ('Quantum, 1,000 steps', U['pqc_1k'], CYAN, 4.2),
            ('Classical kernel', U['k_deg'], AMBER, 1.6)]
    x0, x1 = 0.12, 0.88
    for i, (name, r, col, t0) in enumerate(rows):
        y = 0.64 - i * 0.15
        g = seg(t, t0, t0 + 1.4)
        tag(name, x0, y + 0.045, t, t0 - 0.3, col, size=19, ha='left')
        ax.add_patch(Rectangle((x0, y - 0.018), (x1 - x0), 0.036, color=DIM, alpha=0.35, zorder=2))
        w = (x1 - x0) * r['mean'] / 500 * g
        ax.add_patch(Rectangle((x0, y - 0.018), w, 0.036, color=col, alpha=0.9, zorder=3))
        for j, v in enumerate(r['returns']):
            ax.add_patch(Circle((x0 + (x1 - x0) * v / 500 * g, y - 0.04), 0.005, color=col, alpha=0.6 * g, zorder=4))
        if g > 0.95:
            caption(f"{r['mean']:.0f}", y, t, t0 + 1.3, size=22, x=x0 + w + 0.015, ha='left', weight='bold', color=col)
    caption('Average steps balanced (max 500)  ·  dots = 10 separate runs', 0.25, t, 2.0, size=17, color='#94a3b8')
    caption('15 planned tests, corrected for multiple comparisons:', 0.16, t, 6.2, size=20)
    caption('4 significant, all in favour of the classical kernel', 0.11, t, 6.7, size=22, color=GREEN, weight='bold')


def scene9(t):
    """Round 2: why the kernel wins, regression error per FQI step (log scale)."""
    reset(); chip('ROUND 2', t, 0.0, color=GREEN)
    caption('Why does the classical kernel win?', 0.88, t, 0.3, size=32, weight='bold')
    caption('It fits each learning step ~20x more accurately', 0.81, t, 1.0, size=24, color='#cbd5e1')
    E = R2['regression_error']['uniform']
    bars = [('Quantum\n100 steps', E['pqc']['mean'], '#1e6f95'), ('Quantum\n1,000 steps', E['pqc_1k']['mean'], CYAN),
            ('Classical\nkernel', E['k_deg']['mean'], AMBER)]
    lo, hi = np.log10(2e-4), np.log10(3e-2)
    base, top = 0.18, 0.68
    for i, (name, v, col) in enumerate(bars):
        x = 0.26 + i * 0.24
        g = seg(t, 1.6 + 0.5 * i, 3.0 + 0.5 * i)
        h = (top - base) * (np.log10(v) - lo) / (hi - lo) * g
        ax.add_patch(FancyBboxPatch((x - 0.07, base), 0.14, max(h, 1e-4), boxstyle='round,pad=0,rounding_size=0.01',
                                    fc=col, ec='none', alpha=0.9, zorder=3))
        tag(name, x, base - 0.06, t, 1.4, col, size=18)
        if g > 0.95:
            caption(f'{v:.4f}', base + h + 0.03, t, 3.0 + 0.5 * i, size=19, x=x, color=col, weight='bold')
    caption('error vs the targets (log scale, lower is better)', 0.72, t, 1.6, size=16, color='#94a3b8')
    caption('10x more training barely moves the quantum fit', 0.05, t, 4.6, size=21, color=ROSE)


def _ymap(v, lo=np.log10(0.007), hi=np.log10(0.35), y0=0.2, y1=0.72):
    return y0 + (y1 - y0) * (np.log10(v) - lo) / (hi - lo)


def scene10(t):
    """Round 2 scaling failure at 10+ qubits, then the Round 3 fix (learned weights)."""
    reset()
    chip('ROUND 2', t, 0.0, 6.0, color=GREEN); chip('ROUND 3', t, 6.3, color=AMBER)
    caption('Bigger problems: 2 to 12 qubits', 0.90, t, 0.3, 5.8, size=32, weight='bold')
    caption('Round 3: learn the kernel weights from data', 0.90, t, 6.4, size=30, weight='bold')
    S = R3['scaling']['pqc']
    ds = [2, 4, 6, 8, 10, 12]
    X = lambda d: 0.14 + 0.72 * (d - 2) / 10
    ax.plot([0.14, 0.86], [0.2, 0.2], color=DIM, lw=1.2, zorder=2)
    for d in ds:
        tag(str(d), X(d), 0.165, t, 0.4, '#94a3b8', size=16)
    tag('qubits / inputs', 0.5, 0.125, t, 0.4, '#94a3b8', size=16)
    caption('error vs the exact answer (log scale, lower is better)', 0.80, t, 0.6, 5.8, size=16, color='#94a3b8')

    def series(key, m, col, t0, t1, lw=2.5, mk=None):
        dd = [d for d in ds if m in S.get(key, {}).get(str(d), {})]
        g = seg(t, t0, t1)
        if g <= 0 or not dd:
            return
        xs = np.array([X(d) for d in dd]); ys = np.array([_ymap(S[key][str(d)][m]['loss']) for d in dd])
        xe = xs[0] + (xs[-1] - xs[0]) * g
        xx = np.linspace(xs[0], xe, 60); yy = np.interp(xx, xs, ys)
        glow_line(xx, yy, col, lw=lw)
        for x, y in zip(xs, ys):
            if x <= xe + 1e-6:
                if mk == 's':
                    ax.add_patch(Rectangle((x - 0.008, y - 0.008), 0.016, 0.016, color=col, zorder=6))
                else:
                    glow_dot(x, y, 0.007, col)
    series('pqc', '2000', CYAN, 0.8, 2.6, lw=1.8, mk='s')
    tag('quantum model', X(10), _ymap(0.026) + 0.045, t, 2.4, CYAN, size=17)
    series('k_deg', '4000', '#b7791f', 2.0, 4.0)
    tag('fixed kernel', X(10) - 0.03, _ymap(0.159) + 0.01, t, 3.8, '#d69e2e', size=17, ha='right')
    if t > 4.3:
        a = seg(t, 4.3, 4.8) * (1 - seg(t, 6.0, 6.5))
        ax.add_patch(Circle((X(11), _ymap(0.175)), 0.07, fill=False, ec=ROSE, lw=2.5, alpha=a, zorder=8))
    caption('At 10+ qubits the fixed kernel breaks', 0.06, t, 4.5, 6.0, size=22, color=ROSE, weight='bold')
    series('k_band', '4000', GREEN, 6.8, 9.0, lw=3.2)
    tag('learned weights', X(12), _ymap(0.015) - 0.04, t, 8.8, GREEN, size=19, ha='right')
    caption('Lowest error at every size, and better than the quantum model', 0.06, t, 9.4, size=21,
            color=GREEN, weight='bold')


def scene11(t):
    """Round 3: where the learned kernel puts its weight (12 inputs)."""
    reset(); chip('ROUND 3', t, 0.0, color=AMBER)
    caption('What the rule learns', 0.88, t, 0.3, size=32, weight='bold')
    caption('Fixed weights: spread over complex patterns', 0.80, t, 0.8, 4.6, size=22, color='#d69e2e')
    caption('Learned: almost all on simple patterns', 0.80, t, 5.0, size=22, color=GREEN, weight='bold')
    g = seg(t, 4.2, 6.2)
    vals = (1 - g) * DEG12 + g * LEARN12
    col = AMBER if g < 0.5 else GREEN
    base, top = 0.2, 0.68
    n = len(vals)
    for k, v in enumerate(vals):
        x = 0.12 + 0.76 * k / (n - 1)
        h = (top - base) * v * seg(t, 1.0 + 0.05 * k, 2.2 + 0.05 * k) / 0.75
        ax.add_patch(FancyBboxPatch((x - 0.022, base), 0.044, max(min(h, top - base), 1e-4),
                                    boxstyle='round,pad=0,rounding_size=0.006', fc=col, ec='none', alpha=0.9, zorder=3))
        tag(str(k), x, base - 0.03, t, 0.8, '#94a3b8', size=15)
    tag('how many inputs interact (12-qubit problem)', 0.5, base - 0.075, t, 0.8, '#94a3b8', size=16)
    tag('share of the kernel\'s weight', 0.12, top + 0.03, t, 0.8, '#94a3b8', size=15, ha='left')
    sh = LEARN12[:3].sum() * 100
    caption(f'{sh:.0f}% of the learned weight is on 0-2 interacting inputs', 0.06, t, 6.6, size=21, color=GREEN)


def scene12(t):
    """Findings card for all three rounds."""
    reset()
    caption('Three rounds of testing', 0.89, t, 0.2, size=36, weight='bold')
    rows = [('Round 1: the classical kernel kept up', 'with real RL data and with trainable quantum encodings', CYAN),
            ('Round 2: still true with 10x more quantum training', '10 runs each, corrected tests, ~20x better fit per step', GREEN),
            ('Round 3: a rule to learn the kernel weights', 'lowest error up to 12 qubits, ahead of the quantum model', AMBER)]
    for i, (l1, l2, col) in enumerate(rows):
        y = 0.74 - i * 0.14; t0 = 0.7 + i * 1.3
        a = seg(t, t0, t0 + 0.5)
        if a > 0:
            ax.plot([0.08, 0.10, 0.135], [y + 0.0, y - 0.022, y + 0.03], color=col, lw=5, alpha=a,
                    solid_capstyle='round', solid_joinstyle='round', zorder=5)
        caption(l1, y + 0.016, t, t0 + 0.1, size=22, x=0.17, ha='left', weight='bold')
        caption(l2, y - 0.03, t, t0 + 0.2, size=18, x=0.17, ha='left', color='#cbd5e1')
    caption('Honest limits: no gain in CartPole scores; small, simulated problems', 0.33, t, 4.9, size=18,
            color='#94a3b8')
    caption('Code, data and full results', 0.22, t, 5.8, size=19, color='#94a3b8')
    caption('github.com/Zhussain13/qrl-dequantization-addon', 0.17, t, 6.0, size=22, color=CYAN, weight='bold')
    caption('Shaik Mohammed Zaheed Hussain', 0.09, t, 6.4, size=17, color='#64748b')

def progress(k):
    """Small chapter dots at the bottom edge for the five story scenes (round 1)."""
    if 1 <= k <= 5:
        for j in range(5):
            on = j == k - 1
            ax.add_patch(Circle((0.44 + 0.03 * j, 0.007 + 0.004), 0.006 if on else 0.004,
                                color=INK if on else DIM, zorder=45))


SCENES = [(scene0, 4.5), (scene1, 7.0), (scene2, 9.0), (scene3, 8.0), (scene4, 9.5), (scene5, 11.0), (scene6, 4.0),
          (scene8, 10.0), (scene9, 7.5), (scene10, 12.5), (scene11, 9.0), (scene12, 10.0)]
# scene7 (the round-1 findings card) is superseded by scene12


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
