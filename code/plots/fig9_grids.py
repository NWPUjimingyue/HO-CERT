"""Fig. 9: larger and real transmission grids (IEEE 118 critical lines; public GB 29 and PEGASE 89 data: accuracy, bounds, gain)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from figstyle import *
from hgdraw import layout, bubble, eng_nodes, principal
from exputil import *
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

h = load('expH_case118'); c = setup('case118'); N = c['N']; _, H = pasch_setup(c)
k = h['kappas']; AL = h['A_lin']; cr = h['crit']
cl = [list(map(int, x)) for x in h['clusters']]; memb = {i: g for g, m in enumerate(cl) for i in m}
pos = principal(layout(c, key='case118H', H=H, w_h=0.6))
R = {name: load(f'expR_{name}') for name in ['gb29', 'pegase89']}
GCOL = {'gb29': C_PI, 'pegase89': '#000000'}; GMK = {'gb29': 'D', 'pegase89': 'o'}; GNAME = {'gb29': 'GB 29', 'pegase89': 'PEGASE 89'}

fig, axs = std_grid(2)

# (a) IEEE 118: critical lines under strong coordination
ax = axs[0][0]
j = len(k) - 1; cnt = np.bincount(cr[:, j], minlength=len(c['src'])); CN = Normalize(1, 12)
from matplotlib.colors import ListedColormap
ORD = HOT
for g, mm in enumerate(cl):
    bubble(ax, pos[mm], '#7a7a7a', pad=0.02, alpha=0.0, lw=0.5, z=0, ls=(0, (2.0, 1.2)))
for l, (a, b) in enumerate(zip(c['src'], c['dst'])):
    if cnt[l] > 0:
        ax.plot(*pos[[a, b]].T, color=ORD(CN(cnt[l])), lw=1.2 + 0.25 * min(cnt[l], 12), zorder=3, solid_capstyle='butt')
    else:
        ax.plot(*pos[[a, b]].T, color='#777777', lw=0.5, zorder=1)
eng_nodes(ax, c, pos, bus_col=[C_GRP if i in memb else INK for i in range(N)], s_bus=12, s_gen=10, z=4)
lo_, hi_ = pos.min(0), pos.max(0); ax.set_xlim(lo_[0] - 0.02, hi_[0] + 0.02); ax.set_ylim(lo_[1] - 0.02, hi_[1] + 0.02); net_axes(ax)
ax.set_title(f'IEEE 118, critical lines at $\\kappa={k[j]:g}$', fontsize=8.5, pad=4)
std_cbar(fig, ax, plt.cm.ScalarMappable(norm=CN, cmap=ORD), 'Attacks limited by the line', ticks=[1, 4, 8, 12])
std_letter(fig, ax, 'a')

B = {g: load(f'expT_bounds_{g}') for g in ('case118', 'gb29', 'pegase89')}; s118 = load('expT_sim118')
G3 = ['case118', 'gb29', 'pegase89']; NM = {'case118': 'IEEE 118', 'gb29': 'GB 29', 'pegase89': 'PEGASE 89'}; MK3 = {'case118': '^', 'gb29': 'D', 'pegase89': 'o'}; CO3 = {'case118': C_S, 'gb29': C_PI, 'pegase89': INK}
SIM = {'case118': (s118['A_sim_H'], s118['A_sim_S'], h['A_lin'], h['A_lin_Pi']), **{g: (R[g]['A_sim_H'], R[g]['A_sim_S'], R[g]['A_lin'], R[g]['A_lin_Pi']) for g in R}}

# (b) relative deviation of the first-order threshold from the simulated onset, for H and for the projection surrogate
ax = axs[0][1]
for gi, g in enumerate(G3):
    AHr, ASr, ALr, APr = SIM[g]
    for q, (X, col) in enumerate([(ALr, C_H), (APr, C_PI)]):
        v = 100 * np.abs(X / AHr - 1); v = np.maximum(v[np.isfinite(v)].ravel(), 1e-3)
        boxstrip(ax, [v], [gi + (q - 0.5) * 0.4], col, width=0.32, marker='o' if q == 0 else '^', ms=1.8)
        print(g, ['H', 'Pi'][q], 'n', v.size, 'median', np.median(v).round(4), 'max', v.max().round(3))
    es = np.abs(ASr / AHr - 1); print(g, 'S vs H max %', (100 * np.nanmax(es)).round(3))
ax.axhline(0.25, color=INK2, lw=0.7, ls='--')
ax.set_yscale('log'); ax.set_ylim(7e-4, 200); logticks(ax.yaxis, [0.001, 0.01, 0.1, 1, 10])
ax.set_xticks(range(3)); ax.set_xticklabels([NM[g] for g in G3]); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel(r'$|A_{\rm lin}/A_{\rm c}-1|$ (%)')
ax.legend([Line2D([], [], color=C_H, marker='o', mfc='none', ms=3, lw=1.2), Line2D([], [], color=C_PI, marker='^', mfc='none', ms=3, lw=1.2)], [r'$A_{\rm lin}$ of $\mathcal{H}$ and $\mathcal{S}$', r'$A_{\rm lin}$ of $\Pi$'],
          loc='upper left', fontsize=7, ncol=2, columnspacing=0.9)
std_letter(fig, ax, 'b')

# (c) tightness of the certified bounds for every load bus at kappa = 0 and 10
ax = axs[1][0]; xt = []; xl = []; xpos = 0
for g in G3:
    AHr = SIM[g][0]; kg = list(h['kappas'] if g == 'case118' else R[g]['kappas'])
    for jj, kv in enumerate((0., 10.)):
        ref = AHr[:, kg.index(kv)]; lo = B[g]['A_lo'][:, jj] / ref; up = B[g]['A_up'][:, jj] / ref
        boxstrip(ax, [lo], [xpos - 0.2], C_H, width=0.32, marker='o', ms=1.8)
        boxstrip(ax, [up[np.isfinite(up)]], [xpos + 0.2], C_RED, width=0.32, marker='^', ms=1.8)
        print(g, kv, 'lo med/min/max', np.median(lo).round(4), lo.min().round(4), lo.max().round(5), 'up med/min/max', np.median(up[np.isfinite(up)]).round(4), up.min().round(5), up[np.isfinite(up)].max().round(3), 'finite', np.isfinite(up).sum(), up.size)
        xt.append(xpos); xl.append(f'$\\kappa={kv:g}$'); xpos += 1
for gi, g in enumerate(G3):
    ax.text(2 * gi + 0.5, 0.735, NM[g], ha='center', va='bottom', fontsize=7.5)
    if gi: ax.axvline(2 * gi - 0.5, color=INK2, lw=0.5, ls=':')
ax.axhline(1, color=INK2, lw=0.6); ax.set_ylim(0.72, 1.5)
ax.set_xticks(xt); ax.set_xticklabels(xl); ax.set_xlim(-0.6, xpos - 0.4)
ax.set_ylabel(r'Bound / simulated $A_{\rm c}$')
ax.legend([Line2D([], [], color=C_H, marker='o', mfc='none', ms=3, lw=1.2), Line2D([], [], color=C_RED, marker='^', mfc='none', ms=3, lw=1.2)], [r'$A_{\rm lo}/A_{\rm c}$', r'$A_{\rm up}/A_{\rm c}$'],
          loc='upper left', fontsize=7, ncol=2, columnspacing=0.9)
std_letter(fig, ax, 'c')

# (d) effect of coordination on the onset
ax = axs[1][1]; KV = [2.5, 10., 40.]
for gi, g in enumerate(G3):
    AHr = SIM[g][0]; kg = list(h['kappas'] if g == 'case118' else R[g]['kappas']); Rg = AHr / AHr[:, [0]]
    boxstrip(ax, [Rg[:, kg.index(v)] for v in KV], np.arange(3) + (gi - 1) * 0.28, CO3[g], width=0.22, marker=MK3[g], ms=1.8)
    print(g, 'median gain', [np.median(Rg[:, kg.index(v)]).round(3) for v in KV], 'lowered', [np.mean(Rg[:, kg.index(v)] < 1 - 1e-3).round(3) for v in KV])
ax.axhline(1, color=INK2, lw=0.6, ls='--'); ax.set_yscale('log'); ax.set_ylim(0.5, 14); logticks(ax.yaxis, [0.5, 1, 2, 5, 10])
ax.set_xticks(range(3)); ax.set_xticklabels([f'{x:g}' for x in KV]); ax.set_xlim(-0.5, 2.5)
ax.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); ax.set_ylabel(r'$A_{\rm c}(\kappa)/A_{\rm c}(0)$')
ax.legend([Line2D([], [], color=CO3[g], marker=MK3[g], mfc='none', ms=3, lw=1.2) for g in G3], [NM[g] for g in G3], loc='upper left', fontsize=7)
std_letter(fig, ax, 'd')
savefig(fig, 'fig9_grids')
