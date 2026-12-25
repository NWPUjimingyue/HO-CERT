"""Fig. 11: robustness and small-signal stability (noise, surrogate calibration, damping ratio, H vs S cascades over relay tolerance and loading)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from figstyle import *
from exputil import *
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize

d = {**load('expI_robust39_loading'), **load('expI_robust39_noise_inertia_wave_reset_rayleigh')}
st = load('expS_stability')
RESOL = 100 * 0.45 / 2 ** 12
fig, axs = std_grid(2)

# (a) stochastic power fluctuations
ax = axs[0][0]
sigs = [0.0, 0.05, 0.1, 0.2]; base = d['noise_0.0_0_Alin']
for ki, (col, off, mk) in enumerate([(C_P, -0.18, 'v'), (C_H, 0.18, 'o')]):
    data = []
    for s in sigs:
        seeds = 1 if s == 0 else 3
        data.append(np.concatenate([d[f'noise_{s}_{j}_Asim'][:, ki] / base[:, ki] for j in range(seeds)]))
    boxstrip(ax, data, np.arange(len(sigs)) + off, col, width=0.3, marker=mk, ms=1.8)
ax.axhline(1, color=INK2, lw=0.6, ls='--')
ax.set_xticks(range(len(sigs))); ax.set_xticklabels([f'{s:g}' for s in sigs]); ax.set_xlabel(r'Noise level $s_F$'); ax.set_xlim(-0.5, 3.5)
ax.set_ylabel(r'$A_{\rm c}$ / noise-free $A_{\rm lin}$')
ax.legend([Line2D([], [], color=C_P, marker='v', ms=3, lw=1.2), Line2D([], [], color=C_H, marker='o', ms=3, lw=1.2)],
          [r'$\kappa=0$', r'$\kappa=10$'], loc='upper left', fontsize=6)
std_letter(fig, ax, 'a')

# (b) loading and calibration of the surrogates
ax = axs[0][1]
lss = [0.9, 1.0, 1.1, 1.2, 1.3]
for X, col, ls, mk, nm in [('Pi', C_PI, '-.', '^', r'$\Pi$'), ('Smis', C_P, ':', 'D', r'$\mathcal{S}$, nominal weights'),
                           ('S', C_S, '--', 's', r'$\mathcal{S}$, re-derived')]:
    mx = [max(np.max(np.abs(d[f'load_{l_}_{X}_Asim'] - d[f'load_{l_}_H_Asim']) / d[f'load_{l_}_H_Asim'] * 100), 1e-3) for l_ in lss]
    ax.plot(lss, mx, color=col, ls=ls, marker=mk, ms=3.2, lw=1.0, label=nm)
ax.set_yscale('log'); ax.set_xlabel('Load scaling'); ax.set_ylabel(r'Max. onset error vs $\mathcal{H}$ (%)')
ax.set_ylim(0.02, 12); logticks(ax.yaxis, [0.1, 1, 10], fmt='{:g}'); ax.set_xticks(lss)
ax.legend(loc='upper left', fontsize=5.8, handlelength=2.0)
std_letter(fig, ax, 'b')

# (c) small-signal stability: minimum damping ratio over the gain
ax = axs[1][0]
ks = st['ks']; xk = np.where(ks == 0, 0.3, ks)
for name, ls_, col in [('case39', '-', C_H), ('case118', '--', C_S)]:
    for l_, mk in [(1.0, 'o'), (1.3, 's'), (1.6, '^')]:
        ax.semilogx(xk, st[f'{name}_{l_}_zmin'], color=col, ls=ls_, lw=0.9, marker=mk, ms=2.4, markevery=3, mfc='white', mec=col)
ax.axvline(40, color=INK2, lw=0.6, ls=':')
ax.set_xticks([0.3, 1, 10, 100, 1000]); ax.set_xticklabels(['0', '1', '10', '$10^2$', '$10^3$'])
ax.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); ax.set_ylabel(r'Min. damping ratio $\zeta_{\min}$')
hs = [Line2D([], [], color=C_H, ls='-', lw=1), Line2D([], [], color=C_S, ls='--', lw=1)] + \
     [Line2D([], [], color=INK2, ls='none', marker=m_, ms=3, mfc='white') for m_ in ('o', 's', '^')]
ax.legend(hs, ['IEEE 39', 'IEEE 118', r'1$\times$ load', r'1.3$\times$ load', r'1.6$\times$ load'], loc='lower left', fontsize=5.6,
          handlelength=1.8, ncol=1)
std_letter(fig, ax, 'c')

# (d) relay tolerance and loading: first-order sweep over all 38 attacks with cascades
metrics = [(r'Median gain at $\kappa=40$', '{:.2f}'), (r'Lowered at $\kappa=40$ (%)', '{:.0f}'), (r'$\mathcal{H}\neq\mathcal{S}$ cascades (%)', '{:.1f}')]
als, lds = [0.15, 0.2, 0.3], [1.0, 1.1, 1.2, 1.3]
M = np.full((3, len(als), len(lds)), np.nan); extra = {}
for ai, al in enumerate(als):
    for li, l_ in enumerate(lds):
        try:
            e = load(f'explore_{l_}_{al}')
        except Exception:
            continue
        Al = e['Al']; G = Al[:, -1] / Al[:, 0]
        nm = np.mean([(np.any(np.diff(r) < -1e-3 * r[0]) and np.any(np.diff(r) > 1e-3 * r[0])) for r in Al])
        M[:, ai, li] = [np.median(G), 100 * np.mean(G < 1), 100 * np.mean(e['nt_H_0'] != e['nt_S_0'])]
        extra[(al, l_)] = (np.median(Al[:, 0]), 100 * nm, 100 * np.mean(e['nt_H_1'] != e['nt_H_0']))
ax = axs[1][1]
for ai, (al, col, mk) in enumerate([(0.15, C_S, 'o'), (0.2, C_PI, 's'), (0.3, C_H, '^')]):
    ax.plot(lds, M[2, ai], color=col, lw=1.0, marker=mk, ms=3.8, mfc=col, mec=col, label=f'$\\alpha={al:g}$')
ax.plot([lds[0]], [M[2, 0, 0]], ls='none', marker='o', ms=8.5, mfc='none', mec=INK, mew=0.8, label='default setting')
ax.set_xticks(lds); ax.set_xticklabels([f'{x:g}' for x in lds]); ax.set_xlim(0.95, 1.35); ax.set_ylim(-0.8, 14.5)
ax.set_xlabel('Load scaling'); ax.set_ylabel(r'$\mathcal{H}\neq\mathcal{S}$ cascades (%)')
ax.legend(loc='upper right', fontsize=6, handlelength=1.8, ncol=2, columnspacing=0.8)
std_letter(fig, ax, 'd')
savefig(fig, 'fig11_robust')
for s in sigs:
    seeds = 1 if s == 0 else 3
    v = np.concatenate([d[f'noise_{s}_{j}_Asim'] / base for j in range(seeds)])
    print('noise', s, 'median', np.median(v, 0).round(4), 'min', v.min(0).round(4), 'max', v.max(0).round(4))
print('stability zmin 39', {l_: (st[f'case39_{l_}_zmin'][0].round(3), st[f'case39_{l_}_zmin'][-1].round(3)) for l_ in (1.0, 1.3, 1.6)})
print('stability zmin 118', {l_: (st[f'case118_{l_}_zmin'][0].round(3), st[f'case118_{l_}_zmin'][-1].round(3)) for l_ in (1.0, 1.3, 1.6)})
print('skew', {n: [round(100 * float(st[f'{n}_{l_}_skew']), 2) for l_ in (1.0, 1.3, 1.6)] for n in ('case39', 'case118')})
print('heatmaps', np.round(M, 2)); print('extra (median Alin0, nonmono %, sup changed %)', {k_: np.round(v, 2) for k_, v in extra.items()})
