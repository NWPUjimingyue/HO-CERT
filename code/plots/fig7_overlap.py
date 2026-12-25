"""Fig. 7: triad sets of equal size with the lowest and highest pair overlap and their risk landscapes (IEEE 39)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from figstyle import *
from exputil import *
from sld39 import draw_sld, BUS
from matplotlib.lines import Line2D

d = load('expC_phase39'); k = d['kappas']; As = d['As']; c = setup('case39')
buses = d['buses']; labl = list(map(int, c['labels']))
SETC = [C_H, C_PI, C_S]
fig, axs = std_grid(2)
SHOW = [0, 2]                                      # lowest and highest overlap; the intermediate set is reported in the text
for col, t in enumerate(SHOW):
    axg = axs[0][col]
    T = np.array(d[f'e{t}_s0_H']).astype(int)
    draw_sld(axg, c, line_col=['#9a9a9a'] * len(c['K']), line_lw=[0.5] * len(c['K']), loads=False, breakers=False, gen_names=False,
             labels=False, bus_lw=1.6, highlight_bus=[int(b_) for b_ in buses])
    for tri in T:
        P = np.array([BUS[labl[i]][:2] for i in tri])
        axg.add_patch(plt.Polygon(P, closed=True, fc=matplotlib.colors.to_rgba(SETC[t], 0.45), ec=INK, lw=0.6, zorder=1.5))
    for i in set(int(i) for i in T.ravel()):
        x_, y_, o_, hl_ = BUS[labl[i]]
        axg.plot([x_ - hl_, x_ + hl_] if o_ == 'h' else [x_, x_], [y_, y_] if o_ == 'h' else [y_ - hl_, y_ + hl_], color=SETC[t], lw=2.4,
                 solid_capstyle='butt', zorder=3.2)
    nu = np.mean([float(d[f'e{t}_s{s}_eta']) for s in range(2)])
    ncov = np.mean([len(set(np.array(d[f'e{t}_s{s}_H']).ravel())) for s in range(2)])
    net_axes(axg, fit=True); axg.set_title(f'pair overlap $\\nu\\approx{nu:.2f}$, {ncov:.0f} buses covered', fontsize=8.5, pad=4)
    std_letter(fig, axg, 'ab'[col])

MK = ['o', 's', '^']
# (c) geometric-mean onset gain over the ten attacks, for every triad set
ax = axs[1][0]
for t in range(3):
    for s_ in range(2):
        Al = d[f'e{t}_s{s_}_Alin']; g = np.exp(np.mean(np.log(Al / Al[[0]]), axis=1))
        nu_ = float(d[f'e{t}_s{s_}_eta'])
        ax.plot(np.arange(len(k)), g, color=SETC[t], lw=1.0, ls='-' if s_ == 0 else (0, (3, 2)), marker=MK[t], ms=3.4,
                mfc=SETC[t] if s_ == 0 else 'white', mec=SETC[t], mew=0.8)
ax.axhline(1, color=INK2, lw=0.6, ls=':')
ax.set_xticks(np.arange(len(k))); ax.set_xticklabels([f'{x:g}' for x in k])
ax.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); ax.set_ylabel(r'Onset gain $A_{\rm lin}(\kappa)/A_{\rm lin}(0)$')
ax.set_ylim(0.9, 2.95)
hs = [Line2D([], [], color=SETC[t], lw=1.0, marker=MK[t], ms=3.4, mfc=SETC[t], mec=SETC[t]) for t in range(3)] + \
     [Line2D([], [], color=INK2, lw=1.0, ls='-'), Line2D([], [], color=INK2, lw=1.0, ls=(0, (3, 2)))]
ax.legend(hs, [r'$\nu=0$', r'$\nu=0.19$', r'$\nu\approx0.5$', 'first set', 'second set'], loc='upper left', fontsize=7, ncol=2,
          columnspacing=0.8, handlelength=2.2, handletextpad=0.4)
std_letter(fig, ax, 'c')

# (d) mean cascade size against the attack amplitude, without coordination and at kappa = 40
ax = axs[1][1]
Z0 = np.mean([np.mean(d[f'e0_s{s_}_H_ntrip'][0], axis=1) for s_ in range(2)], axis=0)
ax.plot(As, Z0, color=INK, lw=1.0, ls=(0, (3, 2)), marker='x', ms=3.4, mew=0.8, label=r'$\kappa=0$')
for t in range(3):
    Z = np.mean([np.mean(d[f'e{t}_s{s_}_H_ntrip'][-1], axis=1) for s_ in range(2)], axis=0)
    ax.plot(As, Z, color=SETC[t], lw=1.0, marker=MK[t], ms=3.4, mfc=SETC[t], mec=SETC[t],
            label=[r'$\nu=0$', r'$\nu=0.19$', r'$\nu\approx0.5$'][t] + r', $\kappa=40$')
ax.set_xlim(0.1, 3.1); ax.set_ylim(-0.8, 29); ax.set_yticks([0, 5, 10, 15, 20])
ax.set_xlabel('Attack amplitude $A$ (p.u.)'); ax.set_ylabel(r'Mean number of tripped lines')
ax.legend(loc='upper left', fontsize=7, handlelength=2.2, handletextpad=0.4, ncol=2, columnspacing=1.0)
std_letter(fig, ax, 'd')
savefig(fig, 'fig7_overlap')
for t in range(3):
    for s in range(2):
        Al_ = d[f'e{t}_s{s}_Alin']; g = Al_[-1] / Al_[0]
        print('set', t, s, 'nu', round(float(d[f'e{t}_s{s}_eta']), 2), 'geo-mean gain', round(float(np.exp(np.mean(np.log(g)))), 2),
              'lowered share', round(float(np.mean(Al_[1:] < Al_[0] * (1 - 1e-3))), 2))
