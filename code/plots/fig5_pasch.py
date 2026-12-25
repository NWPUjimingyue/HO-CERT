"""Fig. 5: projection-preserving Pasch trades and island-aware supervision (IEEE 39, strong stress): cascade sizes per trade, effect of supervision."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from figstyle import *
from exputil import *
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

d = load('expD_pasch39'); s2 = load('expD2_pasch_strong'); c = setup('case39'); lab = c['labels']
H0, H1, S0, P0 = s2['f2.5_H_0_ntrip'], s2['f2.5_H_1_ntrip'], s2['f2.5_S_0_ntrip'], s2['f2.5_Pi_0_ntrip']      # (16 configs, 38 attacks)
fig, axs = std_grid(1)

# (a) spread of the cascade size over the 16 trade configurations, per attack and model
ax = axs[0][0]
order = np.argsort(H0.mean(0))[::-1]
x = np.arange(1, H0.shape[1] + 1)
SERIES = [(P0, r'$\Pi$', C_PI, 'D', -0.27), (S0, r'$\mathcal{S}$', C_S, '^', -0.09),
          (H0, r'$\mathcal{H}$ without supervision', C_H, 'o', 0.09), (H1, r'$\mathcal{H}$ with supervision', C_H, 's', 0.27)]
hs, ls = [], []
for X, nm, col, mk, dx in SERIES:
    sp = (X.max(0) - X.min(0))[order]; nz = sp > 0
    ax.vlines(x[nz] + dx, 0, sp[nz], color=col, lw=0.8)
    filled = mk in ('s', '^', 'D')
    h, = ax.plot(x[nz] + dx, sp[nz], ls='none', marker=mk, ms=3.6, mfc=col if filled else 'white', mec=col, mew=0.8)
    hs.append(h if nz.any() else Line2D([], [], ls='none', marker=mk, ms=3.6, mfc=col, mec=col))
    ls.append(f'{nm}: {int(nz.sum())} of {len(sp)} attacks')
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xlim(0, H0.shape[1] + 1); ax.set_ylim(-0.6, 19)
ax.set_xticks([1, 10, 20, 30, 38]); ax.set_yticks([0, 5, 10, 15]); ax.set_xlabel('Attack rank by mean cascade size')
ax.set_ylabel(r'Spread of $n_{\rm trip}$ over the 16 trades')
ax.legend(hs, ls, loc='upper left', fontsize=6, handletextpad=0.3, labelspacing=0.35)
std_letter(fig, ax, 'a')


def bubbles(ax, X, Y, col, mk, xl, yl):
    m = int(max(X.max(), Y.max())) + 1; M = np.zeros((m, m))
    for x, y in zip(X.ravel().astype(int), Y.ravel().astype(int)): M[y, x] += 1
    yy, xx = np.nonzero(M)
    ax.scatter(xx, yy, s=4 + 70 * np.sqrt(M[yy, xx] / M.max()), marker=mk, facecolor='white', edgecolor=col, lw=0.8, zorder=3)
    ax.plot([0, m], [0, m], color=INK2, lw=0.6, zorder=1); ax.set_xlim(-0.8, m); ax.set_ylim(-0.8, m)
    ax.set_xlabel(xl); ax.set_ylabel(yl)
    return M


# (b) supervised against unsupervised cascades
ax = axs[0][1]
Mb = bubbles(ax, H0, H1, C_H, 's', r'$n_{\rm trip}$ without supervision', r'$n_{\rm trip}$ with supervision ($\tau_{\rm s}=0.1$ s)')
cnts = [1, int(round(Mb.max() / 4)), int(Mb.max())]
ax.legend([ax.scatter([], [], s=4 + 70 * np.sqrt(c / Mb.max()), marker='s', facecolor='white', edgecolor=C_H, lw=0.8) for c in cnts],
          [f'{c} scenario' + ('s' if c > 1 else '') for c in cnts], loc='upper left', bbox_to_anchor=(0.0, 0.85), fontsize=6,
          handletextpad=0.4, labelspacing=0.6, borderaxespad=0.3)
ax.text(0.03, 0.97, f'shorter {100 * np.mean(H1 < H0):.0f}%\nlonger {100 * np.mean(H1 > H0):.1f}%', transform=ax.transAxes, va='top',
        fontsize=6.2)
std_letter(fig, ax, 'b')

savefig(fig, 'fig5_pasch')
print('spread>0', {n: int(((X.max(0) - X.min(0)) > 0).sum()) for n, X in [('Pi', P0), ('S', S0), ('H0', H0), ('H1', H1)]},
      'max spread H0', (H0.max(0) - H0.min(0)).max(), 'H1', (H1.max(0) - H1.min(0)).max())
print('equal H/S', np.mean(H0 == S0), 'H>S', np.mean(H0 > S0), 'H<S', np.mean(H0 < S0), 'sup shorter', np.mean(H1 < H0),
      'longer', np.mean(H1 > H0))
for L in ['L1.0', 'L1.15']:
    A = d[f'{L}_A_sim']; print(L, 'max onset spread %', round(100 * np.max((A.max(0) - A.min(0)) / np.median(A, 0)), 3))
