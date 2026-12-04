"""Cinematic explainer, rounds 1-3 (1080x1080, 30 fps).

A small additive-light renderer (OpenCV + NumPy): lines and dots are drawn into per-colour anti-aliased masks,
summed as light, bloomed, tone-mapped, and graded (vignette, slight chromatic fringe, grain). Text is laid
on top with Pillow. Every chart, curve, rollout and number comes from this project's results:
video/video_data.json (round 1) and results/summary_round2.json / summary_round3.json (rounds 2 and 3).
The 3-D camera moves, particles and light are decoration; captions say which parts are data.

Usage: python video/vfx.py [scene ...]  -> video/out/vfx_<k>.mp4 and video/out/vfx_full.mp4
       python video/vfx.py stills       -> stills for checking
"""
import json, os, sys, glob, subprocess
from math import comb
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

W = H = 1080
FPS = 30
OUT = 'video/out'
os.makedirs(OUT, exist_ok=True)
D = json.load(open('video/video_data.json'))
R2 = json.load(open('results/summary_round2.json'))
R3 = json.load(open('results/summary_round3.json'))

COL = dict(cyan=(0.20, 0.72, 1.0), amber=(1.0, 0.62, 0.12), green=(0.18, 0.95, 0.62), rose=(1.0, 0.22, 0.38),
           white=(0.92, 0.95, 1.0), dim=(0.16, 0.22, 0.36), violet=(0.62, 0.45, 1.0), gold=(0.75, 0.55, 0.20))
TXT = dict(cyan=(56, 189, 248), amber=(245, 165, 36), green=(52, 211, 153), rose=(244, 63, 94), white=(236, 240, 246),
           grey=(148, 163, 184), dim=(100, 116, 139))
FONT = dict(title='/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf',
            semi='/usr/share/fonts/opentype/inter/Inter-SemiBold.otf',
            body='/usr/share/fonts/opentype/inter/Inter-Regular.otf',
            med='/usr/share/fonts/opentype/inter/Inter-Medium.otf')
RNG = np.random.default_rng(7)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return float(ease((t - a) / (b - a)))


def win(t, a, b, f=0.5):
    """1 inside [a, b], fading over f seconds at both ends."""
    return seg(t, a, a + f) * (1 - seg(t, b - f, b))


# ------------------------------------------------------------------------------------------- canvas
class Canvas:
    def __init__(self):
        self.masks = {}
        self.F = np.zeros((H, W, 3), np.float32)
        self.texts = []

    def _m(self, col, gain):
        k = (col, gain)
        if k not in self.masks:
            self.masks[k] = np.zeros((H, W), np.uint8)
        return self.masks[k]

    def line(self, pts, col, w=2, a=1.0, gain=1.0, closed=False):
        pts = np.asarray(pts, np.float64)
        if len(pts) < 2 or a <= 0.003:
            return
        ok = np.all(np.isfinite(pts), 1)
        pts = pts[ok]
        if len(pts) < 2:
            return
        p = np.round(np.clip(pts, -4000, 5000) * 16).astype(np.int32)
        cv2.polylines(self._m(col, gain), [p], closed, int(255 * min(a, 1)), max(1, int(w)), cv2.LINE_AA, 4)

    def dot(self, xy, r, col, a=1.0, gain=1.0):
        if a <= 0.003 or not np.all(np.isfinite(xy)):
            return
        c = (int(round(xy[0] * 16)), int(round(xy[1] * 16)))
        cv2.circle(self._m(col, gain), c, max(1, int(r * 16)), int(255 * min(a, 1)), -1, cv2.LINE_AA, 4)

    def ring(self, xy, r, col, w=2, a=1.0, gain=1.0):
        if a <= 0.003:
            return
        c = (int(round(xy[0] * 16)), int(round(xy[1] * 16)))
        cv2.circle(self._m(col, gain), c, max(1, int(r * 16)), int(255 * min(a, 1)), max(1, int(w)), cv2.LINE_AA, 4)

    def rect(self, x0, y0, x1, y1, col, a=1.0, gain=1.0):
        if a <= 0.003:
            return
        cv2.rectangle(self._m(col, gain), (int(x0), int(y0)), (int(x1), int(y1)), int(255 * min(a, 1)), -1)

    def splat(self, xy, col, v=1.0):
        xy = np.asarray(xy)
        if len(xy) == 0:
            return
        x = np.round(xy[:, 0]).astype(int); y = np.round(xy[:, 1]).astype(int)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        vv = np.broadcast_to(np.asarray(v, np.float32), (len(xy),))[ok]
        np.add.at(self.F, (y[ok], x[ok]), vv[:, None] * np.array(COL[col], np.float32))

    def text(self, s, x, y, size, col='white', a=1.0, font='semi', anchor='mm', glow=0.0):
        if a > 0.01:
            self.texts.append((s, x, y, size, col, a, font, anchor, glow))

    def finish(self, bg=(0.012, 0.018, 0.045), exposure=1.25, fade=1.0):
        F = self.F
        for (col, gain), m in self.masks.items():
            F += (m.astype(np.float32) * (gain / 255.0))[..., None] * np.array(COL[col], np.float32)
        # glow-text goes into the light too
        tl = []
        for tx in self.texts:
            img, x0, y0 = text_img(*tx[:8])
            tl.append((img, x0, y0, tx[5], tx[8]))
            if tx[8] > 0:
                _blit_light(F, img, x0, y0, tx[5] * tx[8])
        b1 = cv2.GaussianBlur(F, (0, 0), 2.5)
        s4 = cv2.resize(F, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        b2 = cv2.resize(cv2.GaussianBlur(s4, (0, 0), 4), (W, H))
        b3 = cv2.resize(cv2.GaussianBlur(s4, (0, 0), 14), (W, H))
        L = F + 0.55 * b1 + 0.9 * b2 + 0.7 * b3
        img = BGGRAD * np.array(bg, np.float32) / 0.03 + L
        img = 1.0 - np.exp(-exposure * img)
        # chromatic fringe (scale R and B slightly about the centre)
        img[..., 0] = cv2.warpAffine(img[..., 0], CA_R, (W, H), borderMode=cv2.BORDER_REFLECT)
        img[..., 2] = cv2.warpAffine(img[..., 2], CA_B, (W, H), borderMode=cv2.BORDER_REFLECT)
        img *= VIGNETTE
        for im, x0, y0, a, _ in tl:
            _blit_over(img, im, x0, y0, a)
        img += GRAIN[RNG.integers(0, len(GRAIN))]
        img *= fade
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)


_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
_r = np.hypot((_xx - W / 2) / (W / 2), (_yy - H / 2) / (H / 2))
VIGNETTE = (1 - 0.42 * np.clip(_r / 1.35, 0, 1) ** 2.2)[..., None].astype(np.float32)
BGGRAD = (0.03 * (1.0 + 0.6 * (1 - _yy / H)) * (1 - 0.3 * np.clip(_r, 0, 1)))[..., None].astype(np.float32)
CA_R = cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1.0025)
CA_B = cv2.getRotationMatrix2D((W / 2, H / 2), 0, 0.9975)
GRAIN = [np.random.default_rng(i).normal(0, 0.008, (H, W, 1)).astype(np.float32) for i in range(6)]
_TCACHE = {}


def text_img(s, x, y, size, col, a, font, anchor):
    key = (s, size, col, font)
    if key not in _TCACHE:
        f = ImageFont.truetype(FONT[font], size)
        l, t_, r, b = f.getbbox(s)
        im = Image.new('RGBA', (r - l + 8, b - t_ + 8), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((4 - l, 4 - t_), s, font=f, fill=TXT[col] + (255,))
        _TCACHE[key] = np.asarray(im).astype(np.float32) / 255.0
    im = _TCACHE[key]
    h, w = im.shape[:2]
    x0 = x - w / 2 if anchor[0] == 'm' else (x if anchor[0] == 'l' else x - w)
    y0 = y - h / 2
    return im, int(round(x0)), int(round(y0))


def _clip(im, x0, y0):
    h, w = im.shape[:2]
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb:
        return None
    return im[ya - y0:yb - y0, xa - x0:xb - x0], (slice(ya, yb), slice(xa, xb))


def _blit_over(img, im, x0, y0, a):
    c = _clip(im, x0, y0)
    if c is None:
        return
    sub, sl = c
    al = sub[..., 3:4] * a
    img[sl] = img[sl] * (1 - al) + sub[..., :3] * al


def _blit_light(F, im, x0, y0, g):
    c = _clip(im, x0, y0)
    if c is None:
        return
    sub, sl = c
    F[sl] += sub[..., :3] * sub[..., 3:4] * g


# ------------------------------------------------------------------------------------------- 3-D camera
class Cam:
    def __init__(self, pos=(0, 0, -8), yaw=0.0, pitch=0.0, f=900, cx=W / 2, cy=H / 2):
        self.pos = np.array(pos, float); self.yaw = yaw; self.pitch = pitch; self.f = f; self.cx = cx; self.cy = cy

    def proj(self, P):
        P = np.atleast_2d(np.asarray(P, float)) - self.pos
        cy_, sy_ = np.cos(self.yaw), np.sin(self.yaw)
        x = cy_ * P[:, 0] - sy_ * P[:, 2]; z = sy_ * P[:, 0] + cy_ * P[:, 2]; y = P[:, 1]
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        y2 = cp * y - sp * z; z2 = sp * y + cp * z
        z2 = np.where(z2 > 0.05, z2, np.nan)
        return np.c_[self.cx + self.f * x / z2, self.cy - self.f * y2 / z2], z2


def chip(cv, label, col, t, t0=0.0):
    a = seg(t, t0, t0 + 0.5)
    if a <= 0:
        return
    x0, y0 = 40, 38
    cv.line([(x0, y0), (x0 + 150, y0), (x0 + 150, y0 + 40), (x0, y0 + 40)], col, 2, 0.8 * a, closed=True)
    cv.text(label, x0 + 75, y0 + 21, 19, col, a, 'title')


def caption(cv, s, y, t, t0, t1=1e9, size=34, col='white', font='title', glow=0.0, x=W / 2, anchor='mm'):
    a = win(t, t0, t1) if t1 < 1e8 else seg(t, t0, t0 + 0.5)
    cv.text(s, x, y, size, col, a, font, anchor, glow)


# ------------------------------------------------------------------------------------------- data
def learned_mass(d=12, pre=''):
    a0, out = 3 / 8, []
    for f in sorted(glob.glob(f'results/scaling/{pre}k_band_d{d}_m4000_s*.json')):
        th = np.array(json.load(open(f))['weights'][-1]['theta'])
        m = np.array([th[k] * a0 ** (d - k) * comb(d, k) * (1 - a0) ** k for k in range(d + 1)])
        out.append(m / m.sum())
    deg = np.array([a0 ** (d - k) * comb(d, k) * (1 - a0) ** k for k in range(d + 1)])
    return deg, np.mean(out, 0)


DEG12, LEARN12 = learned_mass()
ROLL = {k: {a: np.array(v) for a, v in D[k].items()} for k in ('rollout_intro', 'rollout_pqc', 'rollout_kernel')}
SLICE = D['slice']


def cartpole(cv, base, scale, x, th, col, a=1.0, cam=None):
    """Neon cart-pole: base = screen position of the track centre."""
    bx, by = base
    cv.line([(bx - 2.6 * scale, by), (bx + 2.6 * scale, by)], 'dim', 2, a, gain=1.6)
    px = bx + x * scale
    cv.line([(px - 40, by - 8), (px + 40, by - 8), (px + 40, by - 34), (px - 40, by - 34)], col, 3, a, closed=True)
    cv.dot((px - 24, by - 4), 6, 'white', 0.6 * a); cv.dot((px + 24, by - 4), 6, 'white', 0.6 * a)
    L = 2.1 * scale
    tip = (px + L * np.sin(th), by - 34 - L * np.cos(th))
    cv.line([(px, by - 34), tip], 'white', 4, a, gain=1.2)
    cv.dot(tip, 11, col, a, gain=1.5)


# ------------------------------------------------------------------------------------------- scenes
def warp_stars(n=1400, seed=3):
    r = np.random.default_rng(seed)
    return np.c_[r.uniform(-30, 30, n), r.uniform(-30, 30, n), r.uniform(0, 120, n)]


STARS = warp_stars()


def s_open(t, cv):
    """Warp through a starfield into a quantum chip; the question."""
    speed = 70 * (1 - seg(t, 2.6, 4.2)) + 2
    z = (STARS[:, 2] - 40 * t - 70 * seg(t, 0, 4.2) * 2) % 120 + 0.5
    cam = Cam((0, 0, 0), f=700)
    P = np.c_[STARS[:, 0], STARS[:, 1], z]
    p1, _ = cam.proj(P)
    p0, _ = cam.proj(np.c_[STARS[:, 0], STARS[:, 1], z + speed * 0.04])
    br = np.clip(1.4 - z / 90, 0, 1)
    for i in range(0, len(P), 1):
        if np.isfinite(p1[i, 0]) and np.isfinite(p0[i, 0]):
            cv.line([p0[i], p1[i]], 'white' if i % 5 else 'cyan', 1 + (i % 7 == 0), 0.85 * br[i], gain=0.9)
    # the chip
    a = seg(t, 2.4, 4.0)
    sc = 1 + 0.1 * t + 6 * seg(t, 7.0, 8.0) ** 2
    c = np.array([W / 2, H / 2 + 40])
    s = 125 * sc
    if a > 0:
        sq = c + s * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        cv.line(sq, 'gold', 3, a, closed=True, gain=1.1)
        for k in range(-4, 5):                                       # traces
            cv.line([c + s * np.array([k / 4.6, -1]), c + s * np.array([k / 4.6, -1.5])], 'gold', 2, 0.5 * a)
            cv.line([c + s * np.array([k / 4.6, 1]), c + s * np.array([k / 4.6, 1.5])], 'gold', 2, 0.5 * a)
            cv.line([c + s * np.array([-1, k / 4.6]), c + s * np.array([-1.5, k / 4.6])], 'gold', 2, 0.5 * a)
            cv.line([c + s * np.array([1, k / 4.6]), c + s * np.array([1.5, k / 4.6])], 'gold', 2, 0.5 * a)
        for q in range(4):
            qx, qy = c + s * np.array([(-0.45, -0.45), (0.45, -0.45), (-0.45, 0.45), (0.45, 0.45)][q])
            pulse = 0.6 + 0.4 * np.sin(5 * t + q)
            cv.dot((qx, qy), 16 * sc ** 0.5, 'cyan', a * pulse, gain=1.6)
            cv.ring((qx, qy), 34 * sc ** 0.6, 'cyan', 2, 0.6 * a)
        cv.line([c + s * np.array([-0.45, -0.45]), c + s * np.array([0.45, -0.45]), c + s * np.array([0.45, 0.45]),
                 c + s * np.array([-0.45, 0.45])], 'cyan', 2, 0.35 * a, closed=True)
    caption(cv, 'Can a classical algorithm', 150, t, 1.2, 7.0, 54, glow=0.25)
    caption(cv, 'replace a quantum AI agent?', 215, t, 1.5, 7.0, 54, glow=0.25)
    caption(cv, 'Testing a 2026 dequantization result, in three rounds', 975, t, 3.2, 7.0, 26, 'grey', 'med')
    caption(cv, 'Rodriguez-Grasa, Jerbi, Sanz & Sweke  ·  arXiv:2609.16266', 1020, t, 3.6, 7.0, 21, 'dim', 'body')


def s_circuit(t, cv):
    """Fly along the four qubit wires; encoding gates rotate by the real CartPole state."""
    zc = -6 + 2.0 * t
    cam = Cam((0.0, 2.6 - 0.5 * seg(t, 0, 4), zc - 2), pitch=-0.24, f=600)
    roll = ROLL['rollout_intro']
    i = min(int(t * 30), len(roll['x']) - 2)
    x, th = roll['x'][i], roll['th'][i]
    xd, thd = (roll['x'][i + 1] - x) * 30, (roll['th'][i + 1] - th) * 30
    state = [x / 2.4, xd / 2, th / 0.21, thd / 2]
    qx = np.array([-2.1, -0.7, 0.7, 2.1])
    zs = np.linspace(0, 40, 400)
    for q in range(4):                                                 # wires as light tubes
        p, z = cam.proj(np.c_[np.full(400, qx[q]), np.zeros(400), zs])
        cv.line(p, 'cyan', 3, 0.55, gain=0.9)
        cv.line(p, 'white', 1, 0.35)
    for layer in range(8):
        zl = 3 + 4.6 * layer
        for q in range(4):                                             # encoding gate ring + needle
            ang = np.linspace(0, 2 * np.pi, 48)
            ring = np.c_[qx[q] + 0.45 * np.cos(ang), 0.45 * np.sin(ang), np.full(48, zl)]
            p, z = cam.proj(ring)
            dz = np.nanmean(z) if np.any(np.isfinite(z)) else np.nan
            if not np.isfinite(dz):
                continue
            fa = np.clip(1.3 - dz / 26, 0, 1)
            cv.line(p, 'cyan', 2, fa, closed=True, gain=1.3)
            phi = state[q] * np.pi / 2 + 0.25 * layer
            nd, _ = cam.proj([[qx[q], 0, zl], [qx[q] + 0.42 * np.sin(phi), 0.42 * np.cos(phi), zl]])
            cv.line(nd, 'white', 3, fa, gain=1.3)
        p, z = cam.proj(np.c_[qx, np.zeros(4), np.full(4, zl + 2.2)])  # entangling rungs flash when passed
        if np.all(np.isfinite(p)):
            flash = np.exp(-((zl + 2.2 - (zc + 6.5)) ** 2) / 2.0)
            cv.line(p, 'violet', 2, 0.35 + 0.65 * flash, gain=1.2 + 1.5 * flash)
            for pp in p:
                cv.dot(pp, 5, 'violet', 0.8)
    for q in range(4):                                                 # travelling amplitude pulses
        for k in range(6):
            zp = (zc + 3 + ((t * 9 + k * 6.7 + q * 2.1) % 40))
            p, z = cam.proj([[qx[q], 0, zp]])
            if np.isfinite(p[0, 0]):
                cv.dot(p[0], 7 * 10 / max(z[0], 1), 'white', np.clip(1.4 - z[0] / 25, 0, 1), gain=2.0)
    names = ['cart position', 'cart velocity', 'pole angle', 'pole spin']
    for q in range(4):
        p, z = cam.proj([[qx[q], -0.9, 3.0]])
        if np.isfinite(p[0, 0]):
            a = win(t, 0.6, 5.0)
            cv.text(names[q], p[0, 0], p[0, 1], 20, 'cyan', a, 'med')
            cv.text(f'{state[q]:+.2f}', p[0, 0], p[0, 1] + 26, 20, 'white', a, 'med')
    caption(cv, 'Inside the quantum agent', 120, t, 0.3, 4.0, 46, glow=0.2)
    caption(cv, 'Each reading of the pole becomes a rotation angle', 120, t, 4.2, 7.6, 34)
    caption(cv, '...re-uploaded layer after layer, then entangled', 120, t, 7.8, 11.0, 34)
    caption(cv, 'live data: a real CartPole episode', 1010, t, 1.0, 11.0, 19, 'grey', 'body')


def s_spectrum(t, cv):
    """The output is a sum of a few waves: the circuit's frequency spectrum."""
    xs = np.linspace(-1, 1, 200)
    q = np.array(SLICE['q'])
    yaw = 0.0
    cam = Cam((0, 0.4 + 1.8 * seg(t, 2.5, 5.5), -8.5 - 1.0 * seg(t, 2.5, 5.5)), yaw=yaw, pitch=-0.05 - 0.2 * seg(t, 2.5, 5.5), f=760)
    a0 = seg(t, 0.2, 1.2)
    P = np.c_[3.2 * xs, 1.3 * q, np.zeros(200)]
    p, _ = cam.proj(P)
    cv.line(p, 'cyan', 4, a0, gain=1.6)
    comps = SLICE['components']
    u = xs * np.pi / 2
    tot = np.zeros(200)
    for j, (k, am, ph) in enumerate(comps):
        g = seg(t, 2.6 + 0.35 * j, 3.8 + 0.35 * j)
        w = am * np.cos(k * u + ph)
        tot += w
        sc = 1.3 / (np.abs(q).max() + 1e-9) / (np.abs(np.array([c[1] for c in comps])).sum() + 1e-9) * 2.2
        P = np.c_[3.2 * xs, 1.3 * w / (max(c[1] for c in comps)) * 0.8, np.full(200, 2.0 * (j + 1) * g)]
        p, _ = cam.proj(P)
        cv.line(p, 'violet' if j % 2 else 'cyan', 3, 0.9 * g, gain=1.2)
    if seg(t, 4.4, 5.0) > 0:
        lp, _ = cam.proj([[3.4, 0.6, 2.0 * len(comps)]])
        cv.text(f'{len(comps)} frequencies', lp[0, 0] + 12, lp[0, 1] - 10, 24, 'cyan', win(t, 4.4, 9.0), 'med', 'lm')
    # comb of frequencies the circuit can express (degeneracy weights)
    g = seg(t, 6.0, 7.2)
    if g > 0:
        fr = {}
        for f_, w_ in D['comb_fixed']['pairs']:
            fr[round(f_, 3)] = fr.get(round(f_, 3), 0) + w_
        ks = sorted(fr)
        mx = max(fr.values())
        for f_ in ks:
            x = W / 2 + f_ * 62
            h = 300 * fr[f_] / mx * g
            cv.line([(x, 980), (x, 980 - h)], 'amber', 7, 0.95, gain=1.3)
            cv.dot((x, 980 - h), 6, 'white', 0.9 * g)
        cv.text('the circuit can only "play" these frequencies', W / 2, 1030, 22, 'amber', g, 'med')
    caption(cv, 'Its output is a sum of a few waves', 120, t, 0.3, 5.6, 42, glow=0.15)
    caption(cv, 'A fixed set of frequencies: the spectrum', 120, t, 5.8, 9.5, 40, glow=0.15)
    caption(cv, "the agent's real output along the pole angle", 210, t, 0.8, 2.6, 21, 'grey', 'body')


def s_shadow(t, cv):
    """A classical kernel rebuilds the function from bumps; then the two Q-surfaces as terrains."""
    xs = np.linspace(-1, 1, 300)
    q = np.interp(xs, np.linspace(-1, 1, len(SLICE['q'])), SLICE['q'])
    pts = np.array(SLICE['kernel_pts']); wts = np.array(SLICE['kernel_w'])
    kern = lambda u, v: np.cos((u - v) * np.pi / 4) ** 10
    full = sum(w_ * kern(xs, p_) for p_, w_ in zip(pts, wts))
    sc = 1.0 / (np.abs(full).max() + 1e-9)
    X = W / 2 + 420 * xs
    a1 = win(t, 0.0, 6.0)
    if a1 > 0:
        cv.line(np.c_[X, 380 - 150 * q], 'cyan', 4, a1, gain=1.4)
        cv.text('quantum', 140, 300, 22, 'cyan', a1, 'med')
        y0 = 720
        cv.line([(X[0], y0), (X[-1], y0)], 'dim', 1, a1, gain=2)
        n = int(np.clip((t - 0.8) / 3.0, 0, 1) * len(pts))
        rec = np.zeros_like(xs)
        for j, (p_, w_) in enumerate(zip(pts, wts)):
            fall = seg(t, 0.8 + 3.0 * j / len(pts), 1.1 + 3.0 * j / len(pts))
            px = W / 2 + 420 * p_
            if fall > 0:
                cv.dot((px, 380 + (y0 - 380) * fall), 6, 'amber', a1, gain=1.6)
            if j < n:
                b = w_ * kern(xs, p_) * sc
                rec += b
                cv.line(np.c_[X, y0 - 150 * np.clip(b, -1.3, 1.3)], 'amber', 1, 0.35 * a1)
        if n > 0:
            cv.line(np.c_[X, y0 - 150 * np.clip(rec, -1.4, 1.4)], 'amber', 4, a1, gain=1.4)
        cv.text('classical kernel: bumps on sampled points', 140 + 160, y0 + 160, 22, 'amber', seg(t, 1.0, 1.5) * a1, 'med')
    # terrains
    g = seg(t, 5.8, 6.8)
    if g > 0:
        cam = Cam((0, 4.2, -7.5), yaw=0.25 * np.sin(0.35 * (t - 6)), pitch=-0.5, f=760)
        for surf, off, col in ((np.array(D['surf_pqc']), -2.3, 'cyan'), (np.array(D['surf_k_uniform']), 2.3, 'amber')):
            n = surf.shape[0]
            u = np.linspace(-1.9, 1.9, n)
            grow = g
            for r in range(0, n, 3):
                P = np.c_[off + u, 0.9 * surf[r] * grow, np.full(n, u[r] * 1.6)]
                p, _ = cam.proj(P)
                cv.line(p, col, 2, 0.8 * g, gain=1.0)
            for c in range(0, n, 6):
                P = np.c_[np.full(n, off + u[c]), 0.9 * surf[:, c] * grow, u * 1.6]
                p, _ = cam.proj(P)
                cv.line(p, col, 1, 0.4 * g)
        cv.text('quantum agent', W / 2 - 250, 930, 24, 'cyan', g, 'med')
        cv.text('classical kernel, on a CPU', W / 2 + 250, 930, 24, 'amber', g, 'med')
        cv.text('learned "push right vs left" values over pole angle and spin', W / 2, 990, 20, 'grey', g, 'body')
    caption(cv, 'The classical "shadow"', 120, t, 0.2, 5.6, 44, glow=0.2)
    caption(cv, 'Built from the same frequencies, it learns on its own', 120, t, 6.0, 10.0, 32)


def s_arena(t, cv):
    """Round 1: the two agents balance side by side (real rollouts), then the round-1 returns."""
    chip(cv, 'ROUND 1', 'cyan', t)
    a = win(t, 0, 6.2, 0.4)
    for k, (key, col, cx) in enumerate((('rollout_pqc', 'cyan', W * 0.27), ('rollout_kernel', 'amber', W * 0.73))):
        r = ROLL[key]
        i = min(int(t * 30), len(r['x']) - 1)
        # perspective floor grid
        for gx in np.linspace(-1, 1, 9):
            cv.line([(cx + gx * 230, 760), (cx + gx * 120, 560)], 'dim', 1, 0.6 * a, gain=1.4)
        for gy in np.linspace(0, 1, 6):
            yy = 560 + 200 * gy ** 1.6
            w_ = 120 + 110 * gy ** 1.6
            cv.line([(cx - w_, yy), (cx + w_, yy)], 'dim', 1, 0.6 * a, gain=1.4)
        cartpole(cv, (cx, 700), 72, r['x'][i], r['th'][i], col, a)
        cv.text('quantum agent' if k == 0 else 'classical kernel', cx, 820, 26, col, a, 'semi')
    g = seg(t, 6.2, 7.2)
    if g > 0:
        R = D['returns']['uniform']
        for k, (vals, col, x) in enumerate(((R['q'], 'cyan', W * 0.36), (R['k'], 'amber', W * 0.64))):
            m = np.mean(vals) * g
            cv.rect(x - 60, 880 - 1.2 * m, x + 60, 880, col, 0.85, gain=1.0)
            for j, v in enumerate(vals):
                cv.dot((x - 50 + 25 * j, 880 - 1.2 * v * g), 6, 'white', 0.9 * g)
            cv.text(f'{np.mean(vals):.0f}', x, 860 - 1.2 * m - 18, 34, col, g, 'title')
        cv.text('average steps balanced, 5 runs each', W / 2, 920, 22, 'grey', g, 'body')
    caption(cv, 'Round 1: who balances longer?', 150, t, 0.3, 6.2, 40, glow=0.15)
    caption(cv, 'The classical kernel matched or beat it', 150, t, 6.4, 10.5, 40, glow=0.15)
    caption(cv, '...but the quantum agent had only 100 training steps', 215, t, 7.6, 10.5, 26, 'rose', 'med')


def s_round2(t, cv):
    """Round 2: 10x training for the quantum agent, 10 seeds, corrected tests; then the regression error."""
    chip(cv, 'ROUND 2', 'green', t)
    c = (W / 2, 470)
    a = win(t, 0, 3.6, 0.4)
    if a > 0:                                                        # power-up
        for k in range(10):
            ph = (t * 0.9 + k / 10) % 1
            cv.ring(c, 260 * (1 - ph) + 30, 'cyan', 3, a * ph, gain=1.2)
        cv.dot(c, 46 + 10 * np.sin(8 * t), 'cyan', a, gain=1.6 + 1.5 * seg(t, 0.5, 3.0))
        ang = RNG.uniform(0, 2 * np.pi, 120); rr = RNG.uniform(60, 380, 120)
        cv.splat(np.c_[c[0] + rr * np.cos(ang), c[1] + rr * np.sin(ang)], 'cyan', 1.5 * a)
        cv.text('10x', c[0], c[1], 64, 'white', a, 'title', glow=0.3)
    U = R2['cartpole']['uniform']
    g = seg(t, 3.6, 5.0)
    if g > 0 and t < 9.0:
        a2 = win(t, 3.6, 9.0, 0.4)
        rows = [('Quantum, 100 steps', U['pqc'], 'cyan', 0.55), ('Quantum, 1,000 steps', U['pqc_1k'], 'cyan', 1.0),
                ('Classical kernel', U['k_deg'], 'amber', 1.0)]
        for j, (nm, r, col, br) in enumerate(rows):
            y = 340 + 150 * j
            x0, x1 = 120, 960
            gj = seg(t, 3.8 + 0.4 * j, 5.2 + 0.4 * j)
            cv.line([(x0, y), (x1, y)], 'dim', 18, 0.5 * a2, gain=1.2)
            cv.line([(x0, y), (x0 + (x1 - x0) * r['mean'] / 500 * gj, y)], col, 18, a2, gain=0.8 * br)
            cv.splat(np.c_[x0 + (x1 - x0) * np.array(r['returns']) / 500 * gj, np.full(len(r['returns']), y + 34)], 'white', 4 * a2)
            for v in r['returns']:
                cv.dot((x0 + (x1 - x0) * v / 500 * gj, y + 34), 4, col, 0.8 * a2)
            cv.text(nm, x0, y - 40, 24, col, a2, 'med', 'lm')
            cv.text(f"{r['mean']:.0f}", x0 + (x1 - x0) * r['mean'] / 500 * gj + 20, y, 30, col, a2 * gj, 'title', 'lm')
        cv.text('average steps balanced  ·  dots = 10 separate runs', W / 2, 800, 22, 'grey', a2, 'body')
        caption(cv, '15 planned tests, corrected: 4 significant', 870, t, 5.8, 9.0, 28, 'white', 'semi')
        caption(cv, 'all in favour of the classical kernel', 915, t, 6.2, 9.0, 28, 'green', 'semi', glow=0.2)
    g3 = seg(t, 9.0, 9.8)
    if g3 > 0:
        E = R2['regression_error']['uniform']
        bars = [('Quantum\n100 steps', E['pqc']['mean'], 'cyan'), ('Quantum\n1,000 steps', E['pqc_1k']['mean'], 'cyan'),
                ('Classical\nkernel', E['k_deg']['mean'], 'amber')]
        lo, hi = np.log10(2e-4), np.log10(3e-2)
        for j, (nm, v, col) in enumerate(bars):
            x = W / 2 + (j - 1) * 260
            gj = seg(t, 9.2 + 0.3 * j, 10.4 + 0.3 * j)
            h = 480 * (np.log10(v) - lo) / (hi - lo) * gj
            cv.rect(x - 70, 840 - h, x + 70, 840, col, 0.8, gain=1.0)
            cv.line([(x - 70, 840 - h), (x + 70, 840 - h)], 'white', 3, gj)
            for li, part in enumerate(nm.split('\n')):
                cv.text(part, x, 880 + 30 * li, 24, col, g3, 'med')
            cv.text(f'{v:.4f}', x, 840 - h - 30, 28, col, gj, 'title')
        caption(cv, 'Why? It fits each learning step ~20x better', 150, t, 9.2, 13.5, 38, glow=0.15)
        caption(cv, 'error vs the learning targets (log scale, lower is better)', 205, t, 9.4, 13.5, 21, 'grey', 'body')
    caption(cv, 'Round 2: give the quantum agent 10x more training', 150, t, 0.3, 3.6, 34, glow=0.15)
    caption(cv, 'Was it a fair fight now?', 150, t, 3.8, 9.0, 40, glow=0.15)


def _graph(cv, t, S, keys, gx0=110, gx1=980, gy0=880, gy1=380, lo=0.007, hi=0.35, a=1.0):
    ds = [2, 4, 6, 8, 10, 12]
    X = lambda d: gx0 + (gx1 - gx0) * (d - 2) / 10
    Y = lambda v: gy0 + (gy1 - gy0) * (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    cv.line([(gx0, gy0), (gx1, gy0)], 'dim', 2, a, gain=1.6)
    for d in ds:
        cv.text(str(d), X(d), gy0 + 28, 22, 'grey', a, 'med')
    cv.text('qubits / inputs', (gx0 + gx1) / 2, gy0 + 64, 20, 'grey', a, 'body')
    pts = {}
    for key, m, col, t0, t1, w in keys:
        dd = [d for d in ds if m in S.get(key, {}).get(str(d), {})]
        g = seg(t, t0, t1)
        if g <= 0 or not dd:
            continue
        xs = np.array([X(d) for d in dd]); ys = np.array([Y(S[key][str(d)][m]['loss']) for d in dd])
        xe = xs[0] + (xs[-1] - xs[0]) * g
        xx = np.linspace(xs[0], xe, 80)
        cv.line(np.c_[xx, np.interp(xx, xs, ys)], col, w, a, gain=1.3)
        for x, y in zip(xs, ys):
            if x <= xe + 1:
                cv.dot((x, y), 7, col, a, gain=1.5)
        pts[key] = (xs, ys)
    return pts, X, Y


SHARDS = np.random.default_rng(11).normal(0, 1, (160, 2))


def s_scaling(t, cv):
    """Round 2 scaling: qubit lattice grows from 2 to 12; the fixed kernel cracks at 10+."""
    chip(cv, 'ROUND 2', 'green', t)
    S = R3['scaling']['pqc']
    d_now = int(np.clip(2 + 2 * int(seg(t, 0.5, 6.0) * 5.999), 2, 12))
    cv.text(f'{d_now} qubits', 170, 300, 40, 'cyan', seg(t, 0.4, 0.9), 'title', glow=0.2)
    for q in range(d_now):                                           # lattice of wires, left edge
        y = 340 + 34 * q
        cv.line([(60, y), (280, y)], 'cyan', 2, 0.55, gain=1.0)
        ph = (t * 0.8 + q * 0.13) % 1
        cv.dot((60 + 220 * ph, y), 4, 'white', 0.9, gain=1.5)
    pts, X, Y = _graph(cv, t, S, [('pqc', '2000', 'cyan', 0.6, 5.0, 3), ('k_deg', '4000', 'amber', 1.0, 6.0, 4)],
                       gx0=380, gx1=1000)
    if 'k_deg' in pts and t > 6.2:                                   # crack
        xs, ys = pts['k_deg']
        k = seg(t, 6.2, 8.5)
        for j, (x, y) in enumerate(zip(xs[-2:], ys[-2:])):
            cv.ring((x, y), 30 + 8 * np.sin(6 * t), 'rose', 3, win(t, 6.2, 11.5))
            sh = SHARDS[j * 80:(j + 1) * 80] * 90 * k
            cv.splat(np.c_[x + sh[:, 0], y + sh[:, 1] + 120 * k ** 2], 'rose', 6 * (1 - 0.6 * k))
    cv.text('quantum model', 1000, Y(0.026) + 46 if 'pqc' in pts else 0, 20, 'cyan', seg(t, 4.0, 4.6), 'med', 'rm')
    cv.text('fixed kernel', 1000, Y(0.195) - 36, 20, 'amber', seg(t, 5.0, 5.6), 'med', 'rm')
    caption(cv, 'Bigger problems: 2 to 12 qubits', 150, t, 0.3, 6.2, 40, glow=0.15)
    caption(cv, 'At 10+ qubits the fixed kernel breaks', 150, t, 6.4, 11.5, 40, 'rose', glow=0.25)
    caption(cv, 'error vs the exact best answer (log scale, lower is better)', 205, t, 0.6, 11.5, 21, 'grey', 'body')


def s_round3(t, cv):
    """Round 3: kernel weight by interaction order as rings; weight flows inward; then the fixed graph."""
    chip(cv, 'ROUND 3', 'amber', t)
    a = win(t, 0, 8.4, 0.5)
    c = (W / 2, 560)
    g = seg(t, 3.4, 6.4)
    wts = (1 - g) * DEG12 + g * LEARN12
    if a > 0:
        for k in range(13):
            r = 34 + 28 * k
            v = wts[k] / wts.max()
            col = 'amber' if g < 0.5 else 'green'
            cv.ring(c, r, col, 3 + int(5 * v), a * (0.12 + 0.88 * v), gain=0.6 + 1.6 * v)
        n = 260                                                      # energy particles flowing inward
        ph = (np.arange(n) / n + 0.35 * t) % 1
        ang = np.arange(n) * 2.399
        if 3.2 < t < 7.0:
            rr = 34 + 28 * (8 * (1 - ph) + 0.5)
            cv.splat(np.c_[c[0] + rr * np.cos(ang), c[1] + rr * np.sin(ang)], 'green', 5 * a * win(t, 3.2, 7.0))
        cv.text('0', c[0], c[1], 22, 'white', a, 'title')
        cv.text('rings: how many inputs interact (0 = centre, 12 = outer)', W / 2, 990, 21, 'grey', a, 'body')
        sh = LEARN12[:3].sum() * 100
        caption(cv, 'Fixed weights sit on complex patterns', 150, t, 0.3, 3.2, 38)
        caption(cv, 'Round 3: learn the weights from the data', 150, t, 3.4, 8.4, 38, 'green', glow=0.2)
        caption(cv, f'{sh:.0f}% of the learned weight moves to 0-2 interacting inputs', 205, t, 5.8, 8.4, 24, 'green', 'med')
    g2 = seg(t, 8.4, 9.2)
    if g2 > 0:
        S = R3['scaling']['pqc']
        pts, X, Y = _graph(cv, t, S, [('pqc', '2000', 'cyan', 8.4, 8.6, 3), ('k_deg', '4000', 'amber', 8.4, 8.6, 3),
                                      ('k_band', '4000', 'green', 9.0, 11.0, 6)], gx0=150, gx1=970, a=g2)
        cv.text('learned weights', 970, Y(0.015) + 44, 24, 'green', seg(t, 10.8, 11.3), 'semi', 'rm')
        cv.text('fixed kernel', 970, Y(0.195) - 36, 20, 'amber', g2, 'med', 'rm')
        cv.text('quantum model', 760, Y(0.039) - 34, 20, 'cyan', g2, 'med')
        caption(cv, 'Lowest error at every size', 150, t, 9.0, 14.0, 42, 'green', glow=0.25)
        caption(cv, 'and ahead of the quantum model, also on non-quantum problems', 205, t, 10.4, 14.0, 24, 'white', 'med')


def s_final(t, cv):
    """Three-round summary card over drifting particles."""
    n = 400
    r = np.random.default_rng(5)
    base = r.uniform(0, 1, (n, 2)) * [W, H]
    drift = np.c_[np.sin(0.3 * t + base[:, 1] / 90) * 20, -t * 18 * r.uniform(0.3, 1, n)]
    cv.splat((base + drift) % [W, H], 'cyan', 0.9)
    rows = [('Round 1', 'The classical kernel kept up, even with real RL data', 'cyan'),
            ('Round 2', 'Still true with 10x more quantum training and fair statistics', 'green'),
            ('Round 3', 'Learned kernel weights: lowest error up to 12 qubits', 'amber')]
    caption(cv, 'Three rounds of testing', 180, t, 0.2, 99, 50, glow=0.25)
    for i, (h, s, col) in enumerate(rows):
        y = 330 + 120 * i
        a = seg(t, 0.8 + 0.9 * i, 1.4 + 0.9 * i)
        cv.dot((120, y), 10, col, a, gain=1.6)
        cv.text(h, 150, y - 18, 30, col, a, 'title', 'lm', glow=0.15)
        cv.text(s, 150, y + 22, 25, 'white', a, 'med', 'lm')
    caption(cv, 'Honest limits: no gain in CartPole scores; small, simulated problems', 720, t, 4.0, 99, 22, 'grey', 'body')
    caption(cv, 'Code, data and full results', 830, t, 5.0, 99, 24, 'grey', 'med')
    caption(cv, 'github.com/Zhussain13/qrl-dequantization-addon', 875, t, 5.2, 99, 30, 'cyan', 'title', glow=0.3)
    caption(cv, 'Shaik Mohammed Zaheed Hussain  ·  CMR Institute of Technology, Bengaluru', 960, t, 5.6, 99, 20, 'dim', 'body')


SCENES = [(s_open, 8.0), (s_circuit, 11.0), (s_spectrum, 9.5), (s_shadow, 10.0), (s_arena, 10.5),
          (s_round2, 13.5), (s_scaling, 11.5), (s_round3, 14.0), (s_final, 10.0)]


def frame(k, t):
    fn, dur = SCENES[k]
    cv = Canvas()
    fn(t, cv)
    fade = min(1.0, t / 0.5, (dur - t) / 0.5)
    return cv.finish(fade=ease(fade))


def render(k):
    fn, dur = SCENES[k]
    tmp = f'{OUT}/vfx_{k}.tmp.mp4'
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
           '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', tmp]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(dur * FPS)):
        p.stdin.write(frame(k, i / FPS).tobytes())
    p.stdin.close()
    if p.wait() == 0:
        os.replace(tmp, f'{OUT}/vfx_{k}.mp4')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'stills':
        ks = [int(a) for a in sys.argv[2:]] or range(len(SCENES))
        for k in ks:
            for frac in (0.3, 0.75):
                Image.fromarray(frame(k, SCENES[k][1] * frac)).save(f'{OUT}/vfxs_{k}_{int(frac * 100)}.png')
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'join':
        with open(f'{OUT}/vfx_list.txt', 'w') as fh:
            for k in range(len(SCENES)):
                fh.write(f"file 'vfx_{k}.mp4'\n")
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', f'{OUT}/vfx_list.txt',
                        '-c', 'copy', f'{OUT}/vfx_full.mp4'], check=True)
        sys.exit()
    for k in [int(a) for a in sys.argv[1:]] or range(len(SCENES)):
        render(k); print('scene', k, 'done', flush=True)
