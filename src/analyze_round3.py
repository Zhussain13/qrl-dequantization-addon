"""Round 3 analysis: kernel weights chosen by marginal likelihood (k_band).

Writes results/summary_round3.json and figs/Fig8_learned_weights.png, figs/Fig9_round3_cartpole.png.
"""
import glob, json, collections
from math import comb
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#7a5cfa', '#8c8c8c']
GRID = '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
rng = np.random.default_rng(0)
summary = {}

# ---------------- scaling MDPs ----------------
rows = [json.load(open(f)) for f in glob.glob('results/scaling/*.json')]
agg = collections.defaultdict(list)
for r in rows:
    agg[(r.get('teacher', 'pqc'), r['model'], r['d'], r['m'])].append(r)
tab = {}
for (te, mo, d, m), rs in sorted(agg.items()):
    tab.setdefault(te, {}).setdefault(mo, {}).setdefault(str(d), {})[str(m)] = dict(
        n=len(rs), loss=float(np.mean([x['loss'] for x in rs])), loss_max=float(np.max([x['loss'] for x in rs])),
        time_per_iter=float(np.mean([x['time_per_iter'] for x in rs])))
summary['scaling'] = tab

LBL = {'k_deg': 'Kernel, degeneracy weights', 'k_degb': 'Kernel + constant (round 2)',
       'k_band': 'Kernel, weights learned (round 3)', 'k_uni': 'Kernel, uniform weights', 'pqc': 'Quantum PQC, m = 2000'}
COL = {'k_deg': C[2], 'k_degb': C[4], 'k_band': C[6], 'k_uni': C[3], 'pqc': C[0]}
ds = [2, 4, 6, 8, 10, 12]
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.5))
for ax, te, title in ((axs[0], 'pqc', 'Rewards from a random PQC'), (axs[1], 'mlp', 'Rewards from a random tanh network')):
    T = tab.get(te, {})
    for mo in ('k_uni', 'k_deg', 'k_degb', 'k_band', 'pqc'):
        if mo not in T:
            continue
        mm = '2000' if mo == 'pqc' else '4000'
        dd = [d for d in ds if mm in T[mo].get(str(d), {})]
        if not dd:
            continue
        ax.plot(dd, [T[mo][str(d)][mm]['loss'] for d in dd], 's--' if mo == 'pqc' else 'o-', color=COL[mo],
                label=LBL[mo], lw=2.2 if mo == 'k_band' else 1.4)
    ax.set_yscale('log'); ax.set_xlabel('Number of inputs d (= qubits)'); ax.set_xticks(ds)
    ax.set_title(f'{title} (kernels: m = 4000)', fontsize=9); ax.grid(color=GRID)
axs[0].set_ylabel('Loss vs exact Q*  (L(Q) / V_max)')
axs[0].legend(fontsize=6.5, frameon=False)

# where the learned kernel puts its weight: share on interaction orders k <= 2 (constant, single inputs, pairs)
a0 = 3 / 8
summary['band_share_low_order'] = {}
for te, mk in (('pqc', 'o'), ('mlp', '^')):
    sh, dd = [], []
    for d in ds:
        rs = [r for r in rows if r.get('teacher', 'pqc') == te and r['model'] == 'k_band' and r['d'] == d and r['m'] == 4000]
        if not rs:
            continue
        v = []
        for r in rs:
            th = np.array(r['weights'][-1]['theta'])
            mass = np.array([th[k] * a0 ** (d - k) * comb(d, k) * (1 - a0) ** k for k in range(d + 1)])
            v.append(mass[:3].sum() / mass.sum())
        sh.append(float(np.mean(v))); dd.append(d)
    summary['band_share_low_order'][te] = dict(zip(map(str, dd), sh))
    axs[2].plot(dd, sh, mk + '-', color=C[6] if te == 'pqc' else C[1],
                label=f'learned, {"PQC" if te == "pqc" else "tanh-network"} rewards')
deg = [sum(a0 ** (d - k) * comb(d, k) * (1 - a0) ** k for k in range(3)) for d in ds]
axs[2].plot(ds, deg, 'o:', color=C[2], label='degeneracy weights (fixed)')
axs[2].set_yscale('log'); axs[2].set_xticks(ds); axs[2].set_xlabel('Number of inputs d')
axs[2].set_ylabel('Kernel weight on interaction orders 0-2')
axs[2].set_title('What the rule learns', fontsize=9); axs[2].legend(fontsize=6.5, frameon=False); axs[2].grid(color=GRID)
fig.tight_layout(); fig.savefig('figs/Fig8_learned_weights.png', dpi=200); plt.close(fig)

# ---------------- CartPole ----------------
REG = ['uniform', 'online', 'offline']
MOD = ['pqc_1k', 'pqc_ts_1k', 'k_deg', 'k_band', 'k_bandr']
ML = {'pqc_1k': 'Quantum, 1000 steps', 'pqc_ts_1k': 'Quantum trainable enc., 1000', 'k_deg': 'Kernel, degeneracy w',
      'k_band': 'Kernel, learned w + ridge', 'k_bandr': 'Kernel, learned w\n(ridge fixed; post hoc)'}


def load(m, r):
    out = {}
    for f in glob.glob(f'results/fqi/cartpole_{m}_{r}_s*.json'):
        z = json.load(open(f)); out[z['seed']] = z
    return out


def boot(x):
    b = rng.choice(x, (5000, len(x))).mean(1)
    return float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def hedges(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / sp * (1 - 3 / (4 * (na + nb) - 9)))


data = {(m, r): load(m, r) for m in MOD for r in REG}
cp = {}
for r in REG:
    for m in MOD:
        x = [z['final_return'] for z in data[(m, r)].values()]
        if x:
            mu, lo, hi = boot(np.array(x))
            re = [np.mean(z['reg_err'][10:]) for z in data[(m, r)].values() if 'reg_err' in z]
            cp.setdefault(r, {})[m] = dict(n=len(x), mean=mu, lo=lo, hi=hi, reg_err=float(np.mean(re)) if re else None)
summary['cartpole'] = cp
tests = []
for r in REG:
    for a, b in (('k_band', 'k_deg'), ('k_band', 'pqc_1k'), ('k_band', 'pqc_ts_1k'),
                 ('k_bandr', 'k_deg'), ('k_bandr', 'pqc_1k'), ('k_bandr', 'pqc_ts_1k')):
        xa = [z['final_return'] for z in data[(a, r)].values()]
        xb = [z['final_return'] for z in data[(b, r)].values()]
        if len(xa) > 2 and len(xb) > 2:
            p = stats.ttest_ind(xa, xb, equal_var=False).pvalue
            tests.append(dict(regime=r, a=a, b=b, diff=float(np.mean(xa) - np.mean(xb)), g=hedges(xa, xb), p=float(p)))
order = np.argsort([t['p'] for t in tests]); run = 0
for i, j in enumerate(order):
    run = max(run, min(1.0, (len(tests) - i) * tests[j]['p'])); tests[j]['p_holm'] = run
summary['cartpole_tests'] = tests

fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
for ax, r in zip(axs, REG):
    for i, m in enumerate(MOD):
        x = [z['final_return'] for z in data[(m, r)].values()]
        if not x:
            continue
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(x)), x, s=10, color=C[i], alpha=0.6)
        mu, lo, hi = boot(np.array(x))
        ax.errorbar(i, mu, [[mu - lo], [hi - mu]], fmt='o', color='k', capsize=3, ms=5)
    ax.set_xticks(range(len(MOD))); ax.set_xticklabels([ML[m] for m in MOD], rotation=35, ha='right',
                                                         rotation_mode='anchor', fontsize=7)
    ax.set_title(r.capitalize(), fontsize=9); ax.grid(axis='y', color=GRID)
axs[0].set_ylabel('Greedy return (max 500)')
fig.suptitle('CartPole, 10 seeds: learned kernel weights vs fixed weights and the 1000-step quantum agents', fontsize=9)
fig.tight_layout(); fig.savefig('figs/Fig9_round3_cartpole.png', dpi=200); plt.close(fig)

json.dump(summary, open('results/summary_round3.json', 'w'), indent=1)

for te in tab:
    print('\nteacher', te)
    for mo in tab[te]:
        print(' ', mo, {d: {m: round(v['loss'], 3) for m, v in tab[te][mo][d].items()} for d in sorted(tab[te][mo], key=int)})
print('\nCartPole')
for r in REG:
    print(r, {m: (round(v['mean']), round(v['lo']), round(v['hi']), v['n'], v['reg_err'] and round(v['reg_err'], 5))
              for m, v in cp.get(r, {}).items()})
for t in tests:
    print(t['regime'], t['a'], 'vs', t['b'], round(t['diff'], 1), 'g', round(t['g'], 2), 'p', round(t['p'], 4),
          'p_holm', round(t['p_holm'], 4))
