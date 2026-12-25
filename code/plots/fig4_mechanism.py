"""Fig. 4: attribution along the surrogate ladder (IEEE 39, demand increase at bus 8): tripped lines and trip sequences.
The phase-difference gaps and the saturation map of Eq. (saturation) are reported in the text."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from figstyle import *
from exputil import load, setup, pasch_setup, DEFAULTS
from sld39 import draw_sld, line_midpoint
from matplotlib.lines import Line2D

d = load('expB_mechanism39'); c = setup('case39'); lab = c['labels']; cl, H = pasch_setup(c)
T0 = DEFAULTS['t0']                     # attack onset in simulation time; all times below are after the onset
t = d['ts_t'] - T0; b = int(d['ts_bus'])
models = [('P', 'P_0'), ('Pi', 'Pi_0'), ('S', 'S_0'), ('H', 'H_0')]
NAME = {'P': r'$\mathcal{P}$', 'Pi': r'$\Pi$', 'S': r'$\mathcal{S}$', 'H': r'$\mathcal{H}$'}

fig, axs = std_grid(1)

# (a) single-line diagram of the trips of H, numbered in trip order; trips of S only drawn thin
ax = axs[0][0]
trH, trS = d['ts_H_0_trip_t'], d['ts_S_0_trip_t']; Lr = len(c['K'])
both = np.isfinite(trH) & np.isfinite(trS); sonly = np.isfinite(trS) & ~np.isfinite(trH)
tcol = [INK if both[l] else (C_S if sonly[l] else None) for l in range(Lr)]
draw_sld(ax, c, line_col=['#9a9a9a'] * Lr, line_lw=[0.55] * Lr, tripped=both | sonly, tripped_col=tcol, groups=cl, group_cols=[C_GRP] * 4, loads=False,
         highlight_bus=b, labels={3, 4, 8, 16, 26, 39}, label_fs=7, trip_cross=False, gen_names=False, breakers=False)
order = np.argsort(trH); k_ = 0
for l in order:
    if not np.isfinite(trH[l]): break
    k_ += 1; mp = line_midpoint(c, l)
    if mp is None: continue
    ax.scatter(*mp, s=44, fc='white', ec=INK, lw=0.8, zorder=7)
    ax.text(*mp, str(k_), fontsize=6.5, ha='center', va='center', zorder=8, color=INK)
ax.legend([Line2D([], [], color=INK, lw=1.3, ls=(0, (2.4, 1.2))), Line2D([], [], color=C_S, lw=1.3, ls=(0, (2.4, 1.2)))],
          [r'tripped in $\mathcal{H}$ (numbered) and $\mathcal{S}$', r'tripped in $\mathcal{S}$ only'],
          loc='upper center', bbox_to_anchor=(0.5, 0.02), fontsize=7, handlelength=2.2, borderaxespad=0.1, ncol=2, columnspacing=1.0)
net_axes(ax); std_letter(fig, ax, 'a')

# (b) trip sequences of the five models
ax = axs[0][1]
lanes = [('P_0', 'P', r'$\mathcal{P}$'), ('Pi_0', 'Pi', r'$\Pi$'), ('S_0', 'S', r'$\mathcal{S}$'), ('H_0', 'H', r'$\mathcal{H}$'),
         ('H_1', 'H', r'$\mathcal{H}$ sup.')]
for y, (tag, k, nm) in enumerate(lanes):
    tr = d[f'ts_{tag}_trip_t'] - T0; ls_ = np.where(np.isfinite(tr))[0]
    ax.axhline(y, color='#b0b0b0', lw=0.5, zorder=0)
    st = STY[k]
    ax.plot(tr[ls_], np.full(len(ls_), y), ls='none', marker='D' if tag == 'H_1' else st['marker'], ms=3.6,
            mfc='white' if tag == 'H_1' else st['color'], mec=st['color'], mew=0.7, zorder=3)
    ax.text(1.03, y, f'{len(ls_)}', fontsize=7, va='center', ha='left', transform=ax.get_yaxis_transform())
ax.set_yticks(range(len(lanes))); ax.set_yticklabels([nm for _, _, nm in lanes])
ax.invert_yaxis(); ax.set_xlim(0.4, 3.65); ax.set_ylim(len(lanes) - 0.5, -0.6); ax.set_xlabel('Trip time after attack onset (s)')
ax.text(1.03, -0.6, 'trips', fontsize=7, ha='left', va='center', transform=ax.get_yaxis_transform())
std_letter(fig, ax, 'b')
savefig(fig, 'fig4_mechanism')
print('saved fig4_mechanism; trips H/S', int(np.isfinite(trH).sum()), int(np.isfinite(trS).sum()))
