"""Fig. 9: larger and real transmission grids (IEEE 118 critical lines; public GB 29 and PEGASE 89 data: accuracy, bounds, gain)."""
import os
import sys
_d = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_d, os.path.join(_d, '..', '..')]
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
        ax.plot(*pos[[a, b]].T, color='#999999', lw=0.45, zorder=1)
eng_nodes(ax, c, pos, bus_col=[C_GRP if i in memb else INK for i in range(N)], s_bus=12, s_gen=10, z=4)
lo_, hi_ = pos.min(0), pos.max(0); ax.set_xlim(lo_[0] - 0.02, hi_[0] + 0.02); ax.set_ylim(lo_[1] - 0.02, hi_[1] + 0.02); net_axes(ax)
ax.set_title(f'IEEE 118, critical lines at $\\kappa={k[j]:g}$', fontsize=7.5, pad=4)
std_cbar(fig, ax, plt.cm.ScalarMappable(norm=CN, cmap=ORD), 'Attacks limited by the line', ticks=[1, 4, 8, 12])
std_letter(fig, ax, 'a')

# (b) real grids: first-order threshold against simulated onsets of H and S
ax = axs[0][1]; allv = []
for name, d in R.items():
    AHr, ASr, ALr = d['A_sim_H'], d['A_sim_S'], d['A_lin']; fin = np.isfinite(AHr) & np.isfinite(ALr)
    ax.plot(AHr[fin], ALr[fin], ls='none', marker=GMK[name], ms=3.4, mfc=GCOL[name], mec=GCOL[name], mew=0.4, label=f'{GNAME[name]}, $\\mathcal{{H}}$')
    fs = np.isfinite(ASr) & np.isfinite(ALr)
    ax.plot(ASr[fs], ALr[fs], ls='none', marker='s', ms=5.6, mfc='none', mec=GCOL[name], mew=0.5, label=f'{GNAME[name]}, $\\mathcal{{S}}$')
    allv += [AHr[fin], ALr[fin]]
allv = np.concatenate(allv); lim = [allv.min() * 0.8, allv.max() * 1.25]
ax.plot(lim, lim, color=INK2, lw=0.7, zorder=0); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
logticks(ax.xaxis, [0.3, 1, 3, 10]); logticks(ax.yaxis, [0.3, 1, 3, 10])
ax.set_xlabel(r'Simulated $A_{\rm c}$ (p.u.)'); ax.set_ylabel(r'First-order $A_{\rm lin}$ (p.u.)')
ax.legend(loc='upper left', fontsize=5.8, handlelength=1.2, ncol=1)
std_letter(fig, ax, 'b')

# (c) real grids: tightness of the certified bounds
ax = axs[1][0]; xt = []; xl = []; xpos = 0
for name, d in R.items():
    AHr = d['A_sim_H']
    for jj in (0, 2):
        lo = d['A_lo'][:, jj] / AHr[:, jj]; up = d['A_up'][:, jj] / AHr[:, jj]
        boxstrip(ax, [lo], [xpos - 0.2], C_H, width=0.32, marker=GMK[name], ms=2.0)
        boxstrip(ax, [up[np.isfinite(up)]], [xpos + 0.2], C_RED, width=0.32, marker=GMK[name], ms=2.0)
        xt.append(xpos); xl.append(f'{GNAME[name].split()[0]}\n$\\kappa={d["kappas"][jj]:g}$'); xpos += 1
ax.axhline(1, color=INK2, lw=0.6)
ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=6.2); ax.set_xlim(-0.6, xpos - 0.4)
ax.set_ylabel(r'Bound / simulated $A_{\rm c}$')
ax.legend([Line2D([], [], color=C_H, lw=1.2), Line2D([], [], color=C_RED, lw=1.2)], [r'$A_{\rm lo}/A_{\rm c}$', r'$A_{\rm up}/A_{\rm c}$'],
          loc='upper left', fontsize=6, ncol=2, columnspacing=0.9)
std_letter(fig, ax, 'c')

# (d) real grids: coordination effect on the onset
ax = axs[1][1]
for gi, (name, d) in enumerate(R.items()):
    AHr = d['A_sim_H']; kk = d['kappas']; Rg = AHr / AHr[:, [0]]
    boxstrip(ax, [Rg[:, jj] for jj in range(1, len(kk))], np.arange(1, len(kk)) + (gi - 0.5) * 0.36, GCOL[name], width=0.3,
             marker=GMK[name], ms=2.0)
ax.axhline(1, color=INK2, lw=0.6, ls='--'); ax.set_yscale('log'); ax.set_ylim(0.55, 4.5); logticks(ax.yaxis, [0.6, 1, 2, 4])
kk = R['gb29']['kappas']; ax.set_xticks(range(1, len(kk))); ax.set_xticklabels([f'{x:g}' for x in kk[1:]]); ax.set_xlim(0.4, len(kk) - 0.4)
ax.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); ax.set_ylabel(r'$A_{\rm c}(\kappa)/A_{\rm c}(0)$')
ax.legend([Line2D([], [], color=GCOL[n], marker=GMK[n], ms=3, lw=1.2) for n in R], [GNAME[n] for n in R], loc='upper left', fontsize=6)
std_letter(fig, ax, 'd')
savefig(fig, 'fig9_grids')
for name, d in R.items():
    AHr, ASr, ALr = d['A_sim_H'], d['A_sim_S'], d['A_lin']; fin = np.isfinite(AHr) & np.isfinite(ALr)
    e = np.abs(ALr[fin] / AHr[fin] - 1); es = np.abs(ASr / AHr - 1)[np.isfinite(ASr) & np.isfinite(AHr)]
    lo = (d['A_lo'][:, [0, 2]] / AHr[:, [0, 2]]).ravel(); up = (d['A_up'][:, [0, 2]] / AHr[:, [0, 2]]).ravel()
    Rg = AHr / AHr[:, [0]]
    print(name, 'n', fin.sum(), 'A_lin err median/max %', np.round(100 * np.median(e), 3), np.round(100 * e.max(), 3),
          'S vs H max %', np.round(100 * es.max(), 3), 'lo median/min', np.round(np.nanmedian(lo), 4), np.round(np.nanmin(lo), 4),
          'lo>1 count', int(np.sum(lo > 1 + 1e-9)), 'up median/max', np.round(np.nanmedian(up[np.isfinite(up)]), 4),
          np.round(np.nanmax(up[np.isfinite(up)]), 4), 'up finite', int(np.isfinite(up).sum()), 'of', up.size,
          'up<1 count', int(np.sum(up[np.isfinite(up)] < 1 - 1e-9)),
          'median gain', np.round(np.median(Rg, 0), 3), 'lowered share', np.round(np.mean(Rg < 1 - 1e-3, 0), 3),
          'Pi err max %', np.round(100 * np.nanmax(np.abs(d['A_lin_Pi'] / ALr - 1)), 2))
