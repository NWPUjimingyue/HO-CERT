"""Fig. 2: test systems with their control groups (schematic; no simulation results)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from figstyle import *
from hgdraw import layout, bubble, eng_nodes, principal, INK, INK2, MUTED
from sld39 import draw_sld, legend_symbols, _bar_ends
from exputil import setup, pasch_setup
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

HULL = '#333333'
norm = Normalize(0.0, 0.25)


def angle(c):
    """Dispatch phase difference |Delta^0_l| of every line (rad)."""
    return np.abs(np.arcsin(np.clip(c['F0'] / c['K'], -1, 1)))

fig = plt.figure(figsize=(DOUBLE, 4.6))
axs, gs = grid_axes(fig, 2, 2, left=0.03, right=0.99, bottom=0.11, top=0.955, wspace=0.06, hspace=0.12)

# (a) IEEE 39 single-line diagram with group controllers
c = setup('case39'); cl, H = pasch_setup(c)
load = angle(c)
lc = [LOAD(norm(v)) for v in load]
ax = axs[0][0]
gc_pos = [(7.0, 15.2), (11.0, 15.2), (15.8, 1.4), (11.8, 1.0)]
draw_sld(ax, c, line_col=['#5a5a5a'] * len(load), line_lw=np.full(len(load), 0.9), groups=cl, gc=None, label_fs=4.6,
         gen_names=True, bus_lw=2.4)
legend_symbols(ax, 18.9, 5.6, fs=5.4, dy=0.78, items=('bus', 'gen', 'xfmr', 'load', 'breaker'))
ax.set_title('IEEE 39 (60 Hz), 4 groups, 16 triads', fontsize=7.5, pad=1)
gh = [Line2D([0], [0], color=GROUP_COLS[g], lw=2.6, solid_capstyle='butt', label=f'group {g + 1}') for g in range(4)]
ax.legend(handles=gh, loc='lower right', ncol=2, fontsize=5.6, handlelength=1.4, columnspacing=0.8, bbox_to_anchor=(1.0, -0.02))
panel_cell(fig, ax, 'a', dx=-0.02, dy=0.0)


def draw_graph(ax, name, title, letter):
    c = setup(name); cl, H = pasch_setup(c)
    pos = layout(c, key=name + 'H', H=H, w_h=0.6) if name != 'pegase89' else layout(c, key=name)
    pos = principal(pos)          # long side horizontal in the wide panel
    load = angle(c)
    for l, (a, b) in enumerate(zip(c['src'], c['dst'])):
        ax.plot(*pos[[a, b]].T, color=LOAD(norm(load[l])), lw=0.85 if c['N'] < 80 else 0.65, zorder=2, solid_capstyle='butt')
    for g, members in enumerate(cl):
        bubble(ax, pos[members], HULL, pad=0.028, alpha=0.0, lw=0.7, z=1, ls=(0, (3, 1.6)), ealpha=1.0)
    s_bus = 9 if c['N'] > 60 else 16
    eng_nodes(ax, c, pos, bus_col=None, s_bus=s_bus, s_gen=14 if c['N'] > 60 else 22)
    lo, hi = pos.min(0), pos.max(0); pad_ = 0.05
    ax.set_xlim(lo[0] - pad_, hi[0] + pad_); ax.set_ylim(lo[1] - pad_, hi[1] + pad_); ax.set_aspect('equal'); ax.set_axis_off()
    ax.set_title(title, fontsize=7.5, pad=1)
    panel_cell(fig, ax, letter, dx=-0.02, dy=0.0)


draw_graph(axs[0][1], 'case118', 'IEEE 118 (60 Hz), 17 groups, 68 triads', 'b')
draw_graph(axs[1][0], 'gb29', 'GB 29 (50 Hz), 4 groups, 16 triads', 'c')
draw_graph(axs[1][1], 'pegase89', 'PEGASE 89 (50 Hz), 13 groups, 52 triads', 'd')

cax = fig.add_axes([0.30, 0.06, 0.4, 0.013])
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=LOAD), cax=cax, orientation='horizontal')
cb.set_label(r'dispatch phase difference $|\Delta^0_\ell|$ (rad)', fontsize=7, labelpad=1); cb.ax.tick_params(labelsize=6, length=2)
savefig(fig, 'fig2_systems')
print('saved fig2_systems')
