"""Statistics, tables and figures for every experiment. Writes results/summary.json and figs/*.png."""
import json, glob, os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

R = 'results/fqi'
os.makedirs('figs', exist_ok=True)
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']   # reference palette, fixed order
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False})

LABEL = {'pqc': 'Quantum\nQ-learning', 'k_deg': 'Kernel\n(degeneracy)', 'k_uni': 'Kernel\n(uniform w)',
         'pqc_ts': 'Quantum\n(trainable enc.)', 'k_prior0.5': 'Kernel\nprior σ=0.5', 'k_ard': 'Kernel\nlearned λ',
         'k_oracle': 'Kernel\nPQC\'s own λ'}
REG = {'uniform': 'Uniform generative model', 'offline': 'Offline random-policy trajectories',
       'online': 'Online ε-greedy replay'}


def load(env, model, regime):
    out = []
    for f in sorted(glob.glob(f'{R}/{env}_{model}_{regime}_s*.json')):
        out.append(json.load(open(f)))
    return out


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float('nan')
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return float('nan')
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


summary = {}

# ------------------------------------------------------------------ CartPole
CP_MODELS = ['pqc', 'k_deg', 'k_uni', 'pqc_ts', 'k_prior0.5', 'k_ard', 'k_oracle']
cp = {}
for r in REG:
    for m in CP_MODELS:
        runs = load('cartpole', m, r)
        if runs:
            cp[(m, r)] = runs
            summary.setdefault('cartpole', {}).setdefault(r, {})[m] = dict(
                n=len(runs), returns=[x['final_return'] for x in runs], mean_ci=ci([x['final_return'] for x in runs]),
                time_mean=float(np.mean([x['time'] for x in runs])))

# tests: kernel vs the quantum model it stands in for
tests = {}
for r in REG:
    for q, ks in (('pqc', ['k_deg', 'k_uni']), ('pqc_ts', ['k_deg', 'k_prior0.5', 'k_ard', 'k_oracle'])):
        if (q, r) not in cp:
            continue
        a = [x['final_return'] for x in cp[(q, r)]]
        for k in ks:
            if (k, r) in cp:
                b = [x['final_return'] for x in cp[(k, r)]]
                tests[f'{k} vs {q} | {r}'] = dict(diff=float(np.mean(b) - np.mean(a)), p=welch(b, a))
summary['cartpole_tests'] = tests

# greedy-action agreement between each kernel and the quantum model, same seed, same probe states
agree = {}
for r in REG:
    for q, ks in (('pqc', ['k_deg']), ('pqc_ts', ['k_deg', 'k_ard', 'k_oracle'])):
        if (q, r) not in cp:
            continue
        for k in ks:
            if (k, r) not in cp:
                continue
            qa = {x['seed']: np.argmax(x['probe_q'], 1) for x in cp[(q, r)]}
            ka = {x['seed']: np.argmax(x['probe_q'], 1) for x in cp[(k, r)]}
            vals = [float((qa[s] == ka[s]).mean()) for s in qa if s in ka]
            agree[f'{k} vs {q} | {r}'] = ci(vals)
summary['cartpole_action_agreement'] = agree

# trained encoding scalings of the quantum model and of the classical learned-scaling kernel
lam_stats = {}
for r in REG:
    if ('pqc_ts', r) in cp:
        lams = np.array([x['lambdas'] for x in cp[('pqc_ts', r)]])          # (seeds, L, 4)
        lam_stats[r] = dict(mean_abs_per_input=np.abs(lams).mean((0, 1)).tolist(),
                            frac_far_from_1=float((np.abs(lams - 1) > 0.5).mean()))
    if ('k_ard', r) in cp:
        lam_stats.setdefault(r, {})['ard_scales'] = [x['scales'] for x in cp[('k_ard', r)]]
summary['cartpole_scalings'] = lam_stats


def dotplot(ax, models, regime, title):
    for i, m in enumerate(models):
        if (m, regime) not in cp:
            continue
        v = np.array([x['final_return'] for x in cp[(m, regime)]])
        mu, h = ci(v)
        col = C[i % len(C)]
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=22, color=col, alpha=0.55,
                   edgecolor='white', linewidth=0.8, zorder=3)
        ax.errorbar(i + 0.3, mu, yerr=h, fmt='o', color=col, ms=6, capsize=0, lw=2, zorder=4)
        ax.text(i + 0.38, mu, f'{mu:.0f}', va='center', fontsize=8, color=INK)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([LABEL[m] for m in models], fontsize=7.5)
    ax.set_ylim(0, 520); ax.set_xlim(-0.5, len(models) - 0.2)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=9.5, color=INK, loc='left')


for models, fname, sup in ((['pqc', 'k_deg', 'k_uni'], 'Fig1_fixed_encoding.png',
                            'CartPole, fixed data encoding: quantum Q-learning vs PQC-inspired kernel FQI'),
                           (['pqc_ts', 'k_deg', 'k_prior0.5', 'k_ard', 'k_oracle'], 'Fig2_trainable_encoding.png',
                            'CartPole, trainable data encoding: which classical kernel keeps up?')):
    fig, axs = plt.subplots(1, 3, figsize=(14.5 if len(models) > 3 else 10, 3.6), sharey=True)
    for ax, r in zip(axs, REG):
        dotplot(ax, models, r, REG[r])
    axs[0].set_ylabel('Greedy return (max 500), 5 seeds')
    fig.suptitle(sup, x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(f'figs/{fname}', dpi=200); plt.close(fig)

# ------------------------------------------------------------------ FrozenLake (exact loss vs Q*)
fl = {}
for env in ('frozenlake', 'frozenlake_slip'):
    for m in ('pqc', 'k_deg'):
        for r in ('uniform', 'online'):
            runs = load(env, m, r)
            if runs:
                fl[(env, m, r)] = runs
                summary.setdefault(env, {}).setdefault(r, {})[m] = dict(
                    loss_qstar=ci([x['loss_qstar'] for x in runs]), success=ci([x['final_return'] for x in runs]),
                    loss_raw=[x['loss_qstar'] for x in runs])
if fl:
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for ax, env, ttl in zip(axs, ('frozenlake', 'frozenlake_slip'), ('FrozenLake 4×4, deterministic', 'FrozenLake 4×4, slippery')):
        for j, r in enumerate(('uniform', 'online')):
            for i, m in enumerate(('pqc', 'k_deg')):
                if (env, m, r) not in fl:
                    continue
                v = np.array([x['loss_qstar'] for x in fl[(env, m, r)]])
                x0 = j * 2.6 + i
                ax.scatter(np.full(len(v), x0) + np.linspace(-0.12, 0.12, len(v)), v, s=22, color=C[i], alpha=0.6,
                           edgecolor='white', linewidth=0.8, zorder=3)
                mu, h = ci(v)
                ax.errorbar(x0 + 0.3, mu, yerr=h, fmt='o', color=C[i], ms=6, lw=2, zorder=4)
        ax.set_xticks([0, 1, 2.6, 3.6])
        ax.set_xticklabels(['PQC', 'Kernel', 'PQC', 'Kernel'])
        ax.text(0.5, -0.2, 'Uniform', transform=ax.get_xaxis_transform(), ha='center', color=INK2)
        ax.text(3.1, -0.2, 'Online replay', transform=ax.get_xaxis_transform(), ha='center', color=INK2)
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(ttl, fontsize=9.5, loc='left', color=INK)
    axs[0].set_ylabel('Base paper\'s loss  E|Q* − Q|')
    fig.tight_layout(); fig.savefig('figs/Fig4_frozenlake.png', dpi=200); plt.close(fig)

# ------------------------------------------------------------------ realizability
if os.path.exists('results/realizability.json'):
    rz = json.load(open('results/realizability.json'))
    s_true = sorted(set(x['s_true'] for x in rz))
    keys = [('fixed', 'Fixed-encoding kernel (λ=1)'), ('prior0.3', 'Prior-averaged kernel (σ=0.3)'),
            ('oracle', 'Kernel with the trained scalings')]
    fig, axs = plt.subplots(1, len(s_true), figsize=(11, 3.3), sharey=True)
    rz_sum = {}
    for ax, st in zip(axs, s_true):
        for i, (k, lab) in enumerate(keys):
            ns = sorted(set(x['n'] for x in rz))
            mu = [np.mean([x[k] for x in rz if x['s_true'] == st and x['n'] == n]) for n in ns]
            ax.plot(ns, np.maximum(mu, 1e-6), '-o', color=C[i], lw=2, ms=4, label=lab)
            rz_sum.setdefault(str(st), {})[k] = dict(zip(map(str, ns), map(float, mu)))
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f'Trained scalings spread  s = {st}', fontsize=9.5, loc='left', color=INK)
        ax.set_xlabel('Training samples'); ax.yaxis.grid(True, color=GRID, lw=0.8)
    axs[0].set_ylabel('Relative test RMSE')
    axs[0].legend(frameon=False, fontsize=7.5, loc='lower left')
    fig.tight_layout(); fig.savefig('figs/Fig3_realizability.png', dpi=200); plt.close(fig)
    summary['realizability'] = rz_sum

json.dump(summary, open('results/summary.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != 'cartpole_scalings'}, indent=1)[:6000])
