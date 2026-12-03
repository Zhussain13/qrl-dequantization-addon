"""Round-2 statistics and figures: 10 seeds, a 10x larger quantum optimisation budget, held-out regression
error, Holm-corrected tests with effect sizes and bootstrap CIs, and the scaling study.
Writes results/summary_round2.json and figs/Fig5-Fig7."""
import json, glob, os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = 'results/fqi'
os.makedirs('figs', exist_ok=True)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#7a5cfa', '#8c8c8c']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False})
SEEDS = range(10)
REG = ['uniform', 'online', 'offline']
REGN = {'uniform': 'Uniform generative model', 'online': 'Online ε-greedy replay', 'offline': 'Offline random-policy'}
MODELS = ['pqc', 'pqc_1k', 'k_deg', 'k_uni', 'pqc_ts', 'pqc_ts_1k', 'k_prior0.5', 'k_ard']
LAB = {'pqc': 'Quantum, 100 steps', 'pqc_1k': 'Quantum, 1000 steps', 'k_deg': 'Kernel, degeneracy w',
       'k_uni': 'Kernel, uniform w', 'pqc_ts': 'Quantum trainable enc., 100',
       'pqc_ts_1k': 'Quantum trainable enc., 1000', 'k_prior0.5': 'Kernel, prior σ = 0.5',
       'k_ard': 'Kernel, learned λ'}
rng = np.random.default_rng(0)


def load(model, regime):
    out = {}
    for s in SEEDS:
        f = f'{R}/cartpole_{model}_{regime}_s{s}.json'
        if os.path.exists(f):
            out[s] = json.load(open(f))
    return out


def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float('nan')] * 2
    bs = rng.choice(x, (n, len(x))).mean(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def hedges_g(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sp if sp > 0 else float('nan')
    return float(d * (1 - 3 / (4 * (na + nb) - 9)))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj


summary = {'cartpole': {}, 'tests': [], 'regression_error': {}, 'scaling': {}}
data = {(m, r): load(m, r) for m in MODELS for r in REG}
for (m, r), runs in data.items():
    if runs:
        x = [v['final_return'] for v in runs.values()]
        summary['cartpole'].setdefault(r, {})[m] = dict(n=len(x), mean=float(np.mean(x)), ci95=boot_ci(x),
                                                       returns=x)

# ---- pre-registered comparisons: every kernel against the strongest quantum agent of its family ----
COMP = [('k_deg', 'pqc_1k'), ('k_uni', 'pqc_1k'), ('k_deg', 'pqc_ts_1k'), ('k_prior0.5', 'pqc_ts_1k'),
        ('k_ard', 'pqc_ts_1k')]
tests = []
for r in REG:
    for k, q in COMP:
        a = [v['final_return'] for v in data[(k, r)].values()]
        b = [v['final_return'] for v in data[(q, r)].values()]
        if len(a) >= 3 and len(b) >= 3:
            tests.append(dict(regime=r, kernel=k, quantum=q, n_kernel=len(a), n_quantum=len(b),
                              diff=float(np.mean(a) - np.mean(b)), g=hedges_g(a, b),
                              p=float(stats.ttest_ind(a, b, equal_var=False).pvalue)))
if tests:
    adj = holm(np.array([t['p'] for t in tests]))
    for t, pa in zip(tests, adj):
        t['p_holm'] = float(pa)
summary['tests'] = tests

# budget effect: does 10x optimisation help the quantum agent?
budget = []
for r in REG:
    for lo, hi in (('pqc', 'pqc_1k'), ('pqc_ts', 'pqc_ts_1k')):
        a = [v['final_return'] for v in data[(hi, r)].values()]
        b = [v['final_return'] for v in data[(lo, r)].values()]
        if len(a) >= 3 and len(b) >= 3:
            budget.append(dict(regime=r, low=lo, high=hi, diff=float(np.mean(a) - np.mean(b)), g=hedges_g(a, b),
                               p=float(stats.ttest_ind(a, b, equal_var=False).pvalue)))
summary['budget_effect'] = budget

# ---- held-out regression error against the same Bellman targets (runs that logged it) ----
for r in REG:
    for m in MODELS:
        errs = [np.mean(v['reg_err'][10:]) for v in data[(m, r)].values() if 'reg_err' in v]
        if errs:
            summary['regression_error'].setdefault(r, {})[m] = dict(n=len(errs), mean=float(np.mean(errs)),
                                                                   ci95=boot_ci(errs))

# ---- figures: CartPole round 2 ----
fig, axs = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
for ax, r in zip(axs, REG):
    for i, m in enumerate(MODELS):
        runs = data[(m, r)]
        if not runs:
            continue
        x = [v['final_return'] for v in runs.values()]
        ax.scatter(np.full(len(x), i) + rng.uniform(-0.15, 0.15, len(x)), x, s=9, color=C[i], alpha=0.55, lw=0)
        lo, hi = boot_ci(x)
        ax.errorbar(i, np.mean(x), yerr=[[np.mean(x) - lo], [hi - np.mean(x)]], fmt='o', color=INK, ms=4,
                    capsize=3, lw=1)
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels([LAB[m] for m in MODELS], fontsize=7, rotation=40, ha='right', rotation_mode='anchor')
    ax.set_title(REGN[r], fontsize=9); ax.grid(axis='y', color=GRID); ax.set_ylim(0, 510)
axs[0].set_ylabel('Greedy return (max 500)')
fig.suptitle('CartPole, 10 seeds: points are seeds, black = mean with bootstrap 95% CI', fontsize=9, color=INK2)
fig.tight_layout(); fig.savefig('figs/Fig5_round2_cartpole.png', dpi=200); plt.close(fig)

# regression error figure
if summary['regression_error']:
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    w = 0.1
    for i, m in enumerate(MODELS):
        ys, lo, hi = [], [], []
        for r in REG:
            e = summary['regression_error'].get(r, {}).get(m)
            ys.append(e['mean'] if e else np.nan)
            lo.append(e['mean'] - e['ci95'][0] if e else 0); hi.append(e['ci95'][1] - e['mean'] if e else 0)
        ax.bar(np.arange(3) + (i - 3.5) * w, ys, w, color=C[i], label=LAB[m].replace('\n', ' '),
               yerr=[lo, hi], error_kw=dict(lw=0.7, capsize=1.5))
    ax.set_xticks(range(3)); ax.set_xticklabels([REGN[r] for r in REG])
    ax.set_ylabel('Held-out regression error\n(normalised MSE vs Bellman targets)')
    ax.set_yscale('log'); ax.grid(axis='y', color=GRID)
    ax.legend(fontsize=6.5, ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.28))
    fig.tight_layout(); fig.savefig('figs/Fig6_regression_error.png', dpi=200); plt.close(fig)

# ---- scaling study ----
sc = [json.load(open(f)) for f in glob.glob('results/scaling/*.json')]
if sc:
    import collections
    agg = collections.defaultdict(list)
    for r in sc:
        agg[(r['model'], r['d'], r['m'])].append(r)
    tab = {}
    for (mo, d, m), rs in sorted(agg.items()):
        tab.setdefault(mo, {}).setdefault(str(d), {})[str(m)] = dict(
            n=len(rs), loss=float(np.mean([x['loss'] for x in rs])), loss_sd=float(np.std([x['loss'] for x in rs])),
            time_per_iter=float(np.mean([x['time_per_iter'] for x in rs])))
    summary['scaling'] = tab
    ds = sorted({r['d'] for r in sc if r['model'] == 'k_deg'})
    ms = sorted({r['m'] for r in sc if r['model'] == 'k_deg'})
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    cmap = plt.get_cmap('viridis')
    for j, d in enumerate(ds):
        y = [tab['k_deg'][str(d)].get(str(m), {}).get('loss', np.nan) for m in ms]
        axs[0].plot(ms, y, 'o-', ms=3, color=cmap(j / max(1, len(ds) - 1)), label=f'd = {d}')
    axs[0].set_xscale('log'); axs[0].set_yscale('log')
    axs[0].set_xticks(ms); axs[0].set_xticklabels([str(m) for m in ms]); axs[0].minorticks_off()
    axs[0].set_xlabel('Samples per FQI iteration m'); axs[0].set_ylabel('Loss L(Q) / V_max  (vs exact Q*)')
    axs[0].set_title('Kernel (degeneracy weights)', fontsize=9); axs[0].legend(fontsize=7, frameon=False, ncol=2)
    axs[0].grid(color=GRID)
    mbig = max(ms)
    for mo, col in (('k_deg', C[2]), ('k_degb', C[4]), ('k_uni', C[3])):
        if mo in tab:
            y = [tab[mo].get(str(d), {}).get(str(mbig), {}).get('loss', np.nan) for d in ds]
            axs[1].plot(ds, y, 'o-', color=col, label={'k_deg': 'Kernel, degeneracy w (decaying)',
                                                         'k_degb': 'Kernel, degeneracy w + constant',
                                                         'k_uni': 'Kernel, uniform w (no decay)'}[mo])
    if 'pqc' in tab:
        dq = sorted(int(k) for k in tab['pqc'])
        axs[1].plot(dq, [tab['pqc'][str(d)]['2000']['loss'] for d in dq], 's--', color=C[0],
                    label='Quantum (PQC), m = 2000')
        axs[1].plot(dq, [tab['k_deg'][str(d)].get('2000', {}).get('loss', np.nan) for d in dq], 'o:', color=C[2],
                    alpha=0.6, label='Kernel degeneracy, m = 2000')
    axs[1].set_yscale('log'); axs[1].set_xlabel('Number of inputs d (= qubits)')
    axs[1].set_ylabel('Loss L(Q) / V_max'); axs[1].set_title(f'Loss vs d (kernels at m = {mbig})', fontsize=9)
    axs[1].legend(fontsize=6.5, frameon=False); axs[1].grid(color=GRID)
    for mo, col in (('k_deg', C[2]), ('k_uni', C[3]), ('pqc', C[0])):
        if mo in tab:
            dd = sorted(int(k) for k in tab[mo])
            mm = '2000'
            axs[2].plot(dd, [tab[mo][str(d)].get(mm, {}).get('time_per_iter', np.nan) for d in dd], 'o-',
                        color=col, label={'k_deg': 'Kernel (degeneracy)', 'k_uni': 'Kernel (uniform)',
                                          'pqc': 'Quantum, simulated (300 steps)'}[mo])
    axs[2].set_yscale('log'); axs[2].set_xlabel('Number of inputs d'); axs[2].set_ylabel('Seconds per FQI iteration')
    axs[2].set_title('Cost per iteration, m = 2000 (CPU)', fontsize=9); axs[2].legend(fontsize=7, frameon=False)
    axs[2].grid(color=GRID)
    fig.tight_layout(); fig.savefig('figs/Fig7_scaling.png', dpi=200); plt.close(fig)

json.dump(summary, open('results/summary_round2.json', 'w'), indent=1)

# ---- console tables ----
for r in REG:
    print(f'\n{r}')
    for m in MODELS:
        e = summary['cartpole'].get(r, {}).get(m)
        if e:
            print(f"  {m:11s} n={e['n']:2d}  {e['mean']:6.1f}  [{e['ci95'][0]:6.1f}, {e['ci95'][1]:6.1f}]")
print('\ntests (Holm over all):')
for t in tests:
    print(f"  {t['regime']:8s} {t['kernel']:11s} vs {t['quantum']:10s} diff {t['diff']:+7.1f}  g {t['g']:+.2f}  "
          f"p {t['p']:.4f}  p_holm {t['p_holm']:.4f}")
print('\nbudget effect:')
for b in budget:
    print(f"  {b['regime']:8s} {b['high']} - {b['low']}: {b['diff']:+.1f}  g {b['g']:+.2f}  p {b['p']:.3f}")
print('\nregression error:')
for r, d in summary['regression_error'].items():
    print(' ', r, {m: round(v['mean'], 5) for m, v in d.items()})
