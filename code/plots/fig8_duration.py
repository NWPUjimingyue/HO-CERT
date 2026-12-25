"""Fig. 8: strength--duration structure of the onset (IEEE 39, bus 16, kappa = 10) and early warning in 600 random scenarios.

Row 1: simulated onset map and strength--duration curves.  Row 2: ROC curves of the stress indices and certificate coverage.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from figstyle import *
from exputil import *
from scipy.stats import spearmanr
from matplotlib.colors import LogNorm, Normalize, LinearSegmentedColormap
from matplotlib.lines import Line2D


def panels_duration(fig, row, letters):
    """Strength--duration panels: onset map at kappa = 10 and onset versus duration for all relay delays."""
    d = load('expE_durdelay39'); Tas = d['Tas']; taus = d['taus']
    A_sim, A_lin, A_lo = d['A_sim'], d['A_lin'], d['A_lo']
    TDm = LinearSegmentedColormap.from_list('td', [SEQ(x) for x in np.linspace(0.0, 1.0, 12)])
    TC = plt.cm.ScalarMappable(norm=Normalize(0, 1.0), cmap=TDm)
    TDcol = TC.to_rgba

    # (a) coordination gain of the simulated onset against attack duration for five relay delays
    ax = row[0]
    R = A_sim[1] / A_sim[0]
    for tp, mk in [(0.0, 'o'), (0.2, 's'), (0.35, 'v'), (0.5, '^'), (1.0, 'D')]:
        j = list(taus).index(tp); col = TDcol(tp)
        ax.semilogx(Tas, R[:, j], color=col, lw=1.0, marker=mk, ms=3.4, mfc=col, mec=col, label=f'$\\tau_{{\\rm p}}={tp:g}$ s')
        if tp > 0: ax.axvline(tp, color=col, lw=0.6, ls=':')
    ax.axhline(1, color=INK2, lw=0.6, ls='--')
    ax.set_yscale('log'); logticks(ax.yaxis, [1, 2, 5, 10]); ax.set_ylim(0.8, 16); ax.set_xlim(0.04, 6)
    ax.set_xlabel(r'Attack duration $T_{\rm a}$ (s)'); ax.set_ylabel(r'Onset gain $A_{\rm c}(\kappa=10)/A_{\rm c}(0)$')
    ax.legend(loc='upper right', fontsize=6, handlelength=1.8)
    std_letter(fig, ax, letters[0])

    # (b) strength--duration curves for all delays (kappa = 10)
    ax = row[1]
    for j, tp in enumerate(taus):
        col = TC.to_rgba(tp)
        ax.loglog(Tas, A_lin[1, :, j], color=col, lw=1.0)
        ax.loglog(Tas, A_lo[1, :, j], color=col, lw=0.6, ls=':')
        ax.loglog(Tas, A_sim[1, :, j], ls='none', marker='o', ms=3.0, mfc='white', mec=col, mew=0.8)
    x = Tas[:5]; jj = list(taus).index(1.0); ax.loglog(x, 0.5 * A_sim[1, 0, jj] * Tas[0] / x, color=INK, lw=0.7, ls='--')
    ax.set_xlabel(r'Attack duration $T_{\rm a}$ (s)'); ax.set_ylabel(r'Critical amplitude (p.u.)')
    ax.set_ylim(0.3, 300); ax.set_xlim(0.04, 6)
    std_cbar(fig, ax, TC, r'Relay delay $\tau_{\rm p}$ (s)', ticks=[0, 0.5, 1])
    ax.legend([Line2D([], [], color=INK2, lw=1.0), Line2D([], [], color=INK2, lw=0.6, ls=':'),
               Line2D([], [], ls='', marker='o', mfc='white', mec=INK2, ms=3), Line2D([], [], color=INK, lw=0.7, ls='--')],
              [r'$A_{\rm lin}$', r'$A_{\rm lo}$', r'$A_{\rm c}$ (simulation)', r'$A\,T_{\rm a}=$ const'], loc='upper right', fontsize=6,
              handlelength=1.8)
    std_letter(fig, ax, letters[1])
    R = A_sim[1] / A_sim[0]
    print('gain range', np.nanmin(R).round(2), np.nanmax(R).round(2), 'median', np.nanmedian(R).round(2))


def roc(s, y):
    o = np.argsort(-s); ys = y[o]
    tpr = np.concatenate([[0], np.cumsum(ys) / ys.sum()]); fpr = np.concatenate([[0], np.cumsum(~ys) / (~ys).sum()])
    return fpr, tpr, np.trapezoid(tpr, fpr)


def panels_warning(fig, row, letters):
    """Early-warning panels: ROC curves of the four stress indices and certificate coverage of the safe scenarios."""
    d = load('expF_predict39')
    rows = d['rows']; A = rows[:, 6]
    y = d['ntrip'] > 0; nt = d['ntrip']; L = A / d['f_A_lin']
    names = [r'$\Lambda_{\rm lin}$', r'$\Lambda_{\rm peak}$', r'$\Lambda_{\rm qs}$', r'$\Lambda_{\rm spec}$']
    scores = [L, d['f_peak'], d['f_qs'], d['f_spec']]
    cols = [C_H, C_S, C_PI, C_P]; lss = ['-', '--', '-.', ':']

    # (c) ROC curves
    ax = row[0]; aucs = []
    for s, nm, col, ls in zip(scores, names, cols, lss):
        fpr, tpr, auc = roc(s, y); aucs.append(auc)
        ax.plot(fpr, tpr, color=col, ls=ls, lw=1.2, label=f'{nm}, AUC {auc:.3f}')
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6)
    ax.set_xlim(-0.01, 1.0); ax.set_ylim(-0.01, 1.045); ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate')
    ax.legend(loc='lower right', fontsize=6.2, handlelength=2.2)
    std_letter(fig, ax, letters[0])
    mis = np.mean((L >= 1) != y)

    # (d) certificate coverage of the non-tripping scenarios
    ax = row[1]
    cert = d['f_cert'] > 0.5
    bins = np.array([0.05, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0]); xs = np.arange(len(bins) - 1)
    cv = np.array([cert[(L >= a) & (L < b) & ~y].mean() if np.any((L >= a) & (L < b) & ~y) else np.nan
                   for a, b in zip(bins[:-1], bins[1:])])
    nn = np.array([np.sum((L >= a) & (L < b) & ~y) for a, b in zip(bins[:-1], bins[1:])])
    ax.bar(xs, 100 * cv, color=C_H, ec=C_H, lw=0.8, width=0.7, label='certified safe')
    ax.bar(xs, 100 * (1 - cv), bottom=100 * cv, color='white', ec=INK2, hatch='////', lw=0.8, width=0.7, label='not certified')
    for x_, n_ in zip(xs, nn):
        ax.text(x_, 102, str(n_), ha='center', va='bottom', fontsize=6)
    ax.set_xticks(xs); ax.set_xticklabels([f'{a:g}–{b:g}' for a, b in zip(bins[:-1], bins[1:])], fontsize=5.8)
    ax.set_ylim(0, 134); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(r'First-order stress $\Lambda_{\rm lin}$'); ax.set_ylabel('Non-tripping scenarios (%)')
    ax.legend(loc='upper left', ncol=2, fontsize=6.2, handlelength=1.4, columnspacing=1.2, borderaxespad=0.3)
    std_letter(fig, ax, letters[1])
    print({n: round(a, 4) for n, a in zip(names, aucs)}, 'mis', mis, 'cert', cert.sum(), (~y).sum(), 'false', (cert & y).sum(),
          'spearman nt', round(spearmanr(L[y], nt[y])[0], 3))


fig, axs = std_grid(2)
panels_duration(fig, axs[0], 'ab')
panels_warning(fig, axs[1], 'cd')
savefig(fig, 'fig8_duration')
