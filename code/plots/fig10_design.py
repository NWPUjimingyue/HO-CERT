"""Fig. 10: certified worst-case design of the coordination gain and coordinated two-bus attacks.

Row 1: guaranteed onset over the gain (IEEE 39 certified A_lo, IEEE 118 A_lin).
Row 2: two-bus A_lin matrix at kappa = 40 and the budget bound (IEEE 39).
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from figstyle import *
from exputil import load
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

C_WORST = '#000000'


def landscape(ax, d, key, title, lab_of, xk, refine=False, top=1.3):
    A = d[key]; cases = d['cases']; ks = d['ks']
    for r_ in A:
        ax.plot(xk, r_, color='#a0a0a0', lw=0.4, zorder=1)
    q10, q50, q90 = np.nanpercentile(A, [10, 50, 90], axis=0)
    ax.plot(xk, q10, color=C_H, lw=0.9, ls='--', zorder=2); ax.plot(xk, q90, color=C_H, lw=0.9, ls='--', zorder=2)
    ax.plot(xk, q50, color=C_H, lw=1.6, zorder=2)
    wc = np.nanmin(A, axis=0); arg = np.nanargmin(A, axis=0)
    ax.plot(xk, wc, color=C_WORST, lw=1.8, zorder=3)
    js = int(np.nanargmax(wc)); kx, ky = xk[js], wc[js]
    if refine:
        r = load('expJ3_refine'); wf = r['Alo_ref'].min(0); jf = int(np.argmax(wf)); kx, ky = r['kf'][jf], wf[jf]
    ax.plot([kx], [ky], ls='none', marker='*', ms=8, mfc=C_RED, mec=C_RED, zorder=7)
    seg_start = 0
    for j in range(1, len(ks) + 1):
        if j == len(ks) or arg[j] != arg[seg_start]:
            jm = (seg_start + j - 1) // 2
            b, s = cases[arg[seg_start]]
            ax.text(xk[jm] * (1.9 if jm == 0 else 1.0), wc[jm] * 0.9, lab_of(int(b), s), ha='center', va='top', fontsize=6)
            seg_start = j
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xticks([0.25, 1, 10, 80]); ax.set_xticklabels(['0', '1', '10', '80'])
    ax.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); ax.set_ylabel('Attack amplitude (p.u.)'); ax.set_title(title, fontsize=7.5)
    ax.set_ylim(np.nanmin(wc) * 0.7, np.nanmax(A) * top)
    return wc, js, (kx, ky)


def panels_design(fig, row, letters):
    """Worst-case design panels: guaranteed onset over the gain for IEEE 39 and IEEE 118."""
    d39 = load('expJ_design_case39'); d118 = load('expJ_design_case118'); v39 = load('expJ_validate_case39')
    ks = d39['ks']; xk = np.where(ks == 0, 0.25, ks)
    labels39 = d39['labels']; labels118 = d118['labels']
    wc39, j39, opt39 = landscape(row[0], d39, 'Alo', r'IEEE 39: certified $A_{\rm lo}$, 38 attacks',
                                 lambda b, s: f'bus {labels39[b]}{"+" if s > 0 else "−"}', xk, refine=True, top=5.5)
    row[0].plot(np.where(v39['ks'] == 0, 0.25, v39['ks']), v39['Asim'], ls='none', marker='o', ms=3.6, mfc='white', mec=C_WORST,
                mew=0.8, zorder=6)
    logticks(row[0].yaxis, [0.2, 0.5, 1, 2, 5])
    wc118, j118, opt118 = landscape(row[1], d118, 'Alin', r'IEEE 118: $A_{\rm lin}$, 54 attacks', lambda b, s: f'bus {labels118[b]}', xk)
    logticks(row[1].yaxis, [0.1, 0.2, 0.5, 1, 2])
    handles = [Line2D([], [], color='#a0a0a0', lw=0.6), Line2D([], [], color=C_H, lw=1.6), Line2D([], [], color=C_H, lw=0.9, ls='--'),
               Line2D([], [], color=C_WORST, lw=1.8), Line2D([], [], ls='none', marker='*', ms=8, color=C_RED),
               Line2D([], [], ls='none', marker='o', ms=3.6, mfc='white', mec=C_WORST, mew=0.8)]
    labels = ['single location', 'median', '10% and 90% quantiles', 'worst case', 'optimal gain', r'simulated worst-case $A_{\rm c}$']
    row[0].legend(handles, labels, loc='upper left', fontsize=5.6, ncol=2, columnspacing=0.6, handlelength=1.6)
    std_letter(fig, row[0], letters[0]); std_letter(fig, row[1], letters[1])
    np.set_printoptions(precision=3, suppress=True)
    for nm, d, key in [('39', d39, 'Alo'), ('118', d118, 'Alin')]:
        A = d[key]; R = A / A[:, [0]]
        print(nm, 'worst', np.nanmin(A, 0), 'median ratio', np.nanmedian(R, 0), 'lowered share', np.mean(R < 1 - 1e-9, 0))
    print('opt39', opt39, 'opt118', opt118, 'ks', ks)


def panels_multibus(fig, row, letters):
    """Two-bus panels: pair threshold matrix at kappa = 40 and pair threshold against the harmonic-mean bound."""
    d = load('expK_multibus39'); s = load('expJ_design_case39'); t0 = load('expK2_tp0')
    ks = d['ks']; A = d['Alin']; meta = d['meta']; lab = d['labels']
    js = [0, list(s['ks']).index(10.0), list(s['ks']).index(40.0)]
    cidx = {(int(b), int(sg)): i for i, (b, sg) in enumerate(s['cases'])}
    cl = [list(map(int, x)) for x in d['clusters']]; gid = {i: n for n, x in enumerate(cl) for i in x}
    LB = sorted(set(int(x) for x in meta[:, 0]) | set(int(x) for x in meta[:, 1]))
    order = [b for g in range(len(cl)) for b in LB if gid.get(b) == g] + [b for b in LB if b not in gid]
    ix = {b: n for n, b in enumerate(order)}; nb = len(order)

    def mat(j, kind):
        M = np.full((nb, nb), np.nan)
        for r, (a, b, sa, sb, kd) in enumerate(meta):
            if kd != kind: continue
            p, q = ix[int(a)], ix[int(b)]
            if kind == 0:
                M[max(p, q), min(p, q)] = A[r, j]
            else:
                v = A[r, j]; u, l = min(p, q), max(p, q)
                M[u, l] = np.nanmin([M[u, l], v]) if np.isfinite(M[u, l]) else v
        return M

    # (c) median and weakest threshold of single-bus, joint-increase and transfer patterns against the gain
    ax = row[0]
    single = s['Alin'][:, js]
    GR = [(single, 'single bus', C_PI, 'D'), (A[meta[:, 4] == 0], 'joint increase', C_H, 'o'), (A[meta[:, 4] == 1], 'transfer', C_S, '^')]
    xs = np.arange(len(ks))
    for X, nm, col, mk in GR:
        ax.plot(xs, np.nanmedian(X, 0), color=col, lw=1.0, marker=mk, ms=3.8, mfc=col, mec=col, label=f'{nm}, median')
        ax.plot(xs, np.nanmin(X, 0), color=col, lw=1.0, ls=(0, (3, 2)), marker=mk, ms=3.8, mfc='white', mec=col, mew=0.8,
                label=f'{nm}, weakest')
        print('multibus', nm, 'median', np.round(np.nanmedian(X, 0), 3), 'min', np.round(np.nanmin(X, 0), 3))
    ax.set_yscale('log'); logticks(ax.yaxis, [0.2, 0.5, 1, 2]); ax.set_ylim(0.15, 2.2)
    ax.set_xticks(xs); ax.set_xticklabels([f'{x:g}' for x in ks]); ax.set_xlim(-0.3, len(ks) - 0.7)
    ax.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); ax.set_ylabel(r'$A_{\rm lin}$ (p.u., total power)')
    ax.legend(loc='upper left', fontsize=5.6, ncol=2, columnspacing=0.6, handlelength=2.0, handletextpad=0.3)
    std_letter(fig, ax, letters[0])

    # (d) budget bound: pair threshold against the harmonic mean of the single-bus thresholds
    ax = row[1]
    for j, mk in [(0, 'o'), (2, 's')]:
        hm = np.array([2 / (1 / s['Alin'][cidx[(a, sa)], js[j]] + 1 / s['Alin'][cidx[(b, sb)], js[j]]) for a, b, sa, sb, _ in meta])
        for kind, col in [(0, C_H), (1, C_S)]:
            mm = meta[:, 4] == kind
            ax.plot(hm[mm], A[mm, j], ls='none', marker=mk, ms=2.4, mfc=col, mec=col, mew=0.2)
    for k_, mk in [(0.0, 'o'), (40.0, 's')]:
        ax.plot(t0[f'hm_{k_}'], t0[f'pair_{k_}'], ls='none', marker=mk, ms=4.0, mfc='white', mec=INK, mew=0.7, zorder=4)
    lim = [0.17, 15]; ax.plot(lim, lim, color=INK, lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xscale('log'); ax.set_yscale('log')
    logticks(ax.xaxis, [0.2, 0.5, 1, 2, 5, 10]); logticks(ax.yaxis, [0.2, 0.5, 1, 2, 5, 10])
    ax.set_xlabel(r'Harmonic mean of single-bus $A_{\rm lin}$ (p.u.)'); ax.set_ylabel(r'Two-bus $A_{\rm lin}$ (p.u.)')
    ax.legend([Line2D([], [], marker='o', ls='', color=C_H, ms=3), Line2D([], [], marker='o', ls='', color=C_S, ms=3),
               Line2D([], [], marker='o', ls='', mfc='white', mec=INK, ms=4), Line2D([], [], marker='s', ls='', mfc='none', mec=INK2, ms=3.5)],
              [r'joint increase, $\tau_{\rm p}=0.5$ s', r'transfer, $\tau_{\rm p}=0.5$ s', r'sample, $\tau_{\rm p}=0$', r'squares: $\kappa=40$'],
              loc='lower right', fontsize=6, handletextpad=0.3)
    std_letter(fig, ax, letters[1])


fig, axs = std_grid(2)
panels_design(fig, axs[0], 'ab')
panels_multibus(fig, axs[1], 'cd')
savefig(fig, 'fig10_design')
