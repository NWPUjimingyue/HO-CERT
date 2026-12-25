"""Fig. 6: structural mechanism (HO-PTDF prediction, strong-coordination limit by line class, relief and amplification maps)."""
import os
import sys
_d = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_d, os.path.join(_d, '..', '..')]
import numpy as np
from figstyle import *
from exputil import *
from sld39 import draw_sld, line_midpoint
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import Normalize


def classes(c, cl):
    N = c['N']; comp = -np.ones(N, int)
    for n, x in enumerate(cl): comp[list(x)] = n
    src, dst = c['src'], c['dst']; rad = c['radial']
    internal = (comp[src] >= 0) & (comp[src] == comp[dst]) & ~rad
    boundary = ((comp[src] >= 0) | (comp[dst] >= 0)) & ~internal & ~rad
    return np.where(internal, 0, np.where(boundary, 1, 2))


d = load('expA_sweep39'); c = setup('case39'); lab = c['labels']
cl = [list(map(int, x)) for x in d['clusters']]; cls39 = classes(c, cl)
h = load('expH_case118'); c1 = setup('case118'); cl1 = [list(map(int, x)) for x in h['clusters']]; cls118 = classes(c1, cl1)
k = d['kappas']; AH = d['A_sim_H']; crit = d['crit_line']; chi = d['chi']; dF = d['dF_qs']; dFinf = d['dF_inf']; nC = len(AH)
CLC = [C_H, C_S, '#8c8c8c']; CLN = ['internal', 'boundary', 'outside']; HATCH = ['', '////', '....']

fig, axs = std_grid(2)

# (a) HO-PTDF prediction of the initial onset sensitivity
ax = axs[0][0]
l0 = crit[:, 0]; pred = -chi[np.arange(nC), l0] / np.abs(dF[np.arange(nC), l0]); obs = (np.log(AH[:, 1]) - np.log(AH[:, 0])) / (k[1] - k[0])
AL1 = h['A_lin']; cr1 = h['crit']; nb = len(AL1)
p1 = -h['chi'][np.arange(nb), cr1[:, 0]] / np.abs(h['dFqs'][np.arange(nb), cr1[:, 0]])
o1 = (np.log(AL1[:, 1]) - np.log(AL1[:, 0])) / (h['kappas'][1] - h['kappas'][0]); ok = np.isfinite(p1) & np.isfinite(o1)
for X, Y, mk, col in [(pred, obs, 'o', C_H), (p1[ok], o1[ok], '^', C_S)]:
    q1 = (X > 0) == (Y > 0)
    ax.plot(X[q1], Y[q1], ls='none', marker=mk, ms=3.4, mfc=col, mec=col, mew=0.4, zorder=3)
    ax.plot(X[~q1], Y[~q1], ls='none', marker=mk, ms=3.8, mfc='white', mec=col, mew=0.8, zorder=3)
ax.axhline(0, color=INK2, lw=0.5); ax.axvline(0, color=INK2, lw=0.5)
xl = np.percentile(np.abs(np.r_[pred, p1[ok]]), 99) * 1.15; yl = np.percentile(np.abs(np.r_[obs, o1[ok]]), 99) * 1.15
ax.set_xlim(-0.22 * xl, xl); ax.set_ylim(-0.32 * yl, 1.3 * yl)
ax.set_xlabel(r'Predicted $-\xi_{\ell_{\rm c}}/|\delta F_{\ell_{\rm c}}|$'); ax.set_ylabel(r'Observed initial slope of $\ln A_{\rm c}$')
ag39 = np.mean((pred > 0) == (obs > 0)); ag118 = np.mean((p1[ok] > 0) == (o1[ok] > 0))
ax.legend([Line2D([], [], marker='o', ls='', color=C_H, ms=3.4), Line2D([], [], marker='^', ls='', color=C_S, ms=3.4),
           Line2D([], [], marker='o', ls='', mfc='white', mec=INK, ms=3.6)],
          ['IEEE 39', 'IEEE 118', 'sign mispredicted'], loc='lower right', bbox_to_anchor=(1.0, 0.36), fontsize=6, handletextpad=0.3)
std_letter(fig, ax, 'a')


# class shares of the critical lines (reported in the text)
def shares_of(cls, cr, nk):
    return np.array([[np.mean(cls[cr[:, j]] == q) for q in range(3)] for j in range(nk)])


s39 = shares_of(cls39, crit, len(k)); s118 = shares_of(cls118, cr1, len(h['kappas']))

# (b) strong-coordination limit by line class
ax = axs[0][1]
ratio = np.abs(dFinf) / np.maximum(np.abs(dF), 1e-9); sig = np.abs(dF) > 1e-3 * np.abs(dF).max(axis=1, keepdims=True)
vals = [ratio[:, cls39 == g][sig[:, cls39 == g]] for g in range(3)]
boxstrip(ax, [np.clip(vals[1], 1e-2, 1e2), np.clip(vals[2], 1e-2, 1e2)], [1, 2], INK, width=0.45, marker='o', ms=1.8)
for g, col in [(1, C_S), (2, '#5a5a5a')]:
    ax.text(g, 160, f'{100 * np.mean(vals[g] > 1):.0f}% amplified', ha='center', va='bottom', fontsize=6)
ax.annotate('', xy=(0, 1.2e-2), xytext=(0, 0.6), arrowprops=dict(arrowstyle='-|>', color=C_H, lw=1.0, mutation_scale=7))
ax.text(0, 2.5, f'all {vals[0].size}\nrelieved', ha='center', va='bottom', fontsize=6, color=C_H)
ax.axhline(1, color=INK2, lw=0.6, ls='--')
ax.set_yscale('log'); ax.set_ylim(8e-3, 600); logticks(ax.yaxis, [0.01, 0.1, 1, 10, 100], fmt='{:g}')
ax.set_xticks(range(3)); ax.set_xticklabels(CLN); ax.set_xlim(-0.6, 2.6)
ax.set_ylabel(r'$|\delta F^\infty_\ell|/|\delta F_\ell(0)|$')
std_letter(fig, ax, 'b')

# (c), (d) single-line diagrams of relief and amplification in the strong-coordination limit
nrm = Normalize(-2, 2); RC = DIV_LINE
for (bus, tag), ax in zip([(4, 'c'), (23, 'd')], [axs[1][0], axs[1][1]]):
    ci = [i for i, (b, s_) in enumerate(d['cases']) if lab[int(b)] == bus and s_ < 0][0]
    lr = np.log10(np.clip(ratio[ci], 1e-2, 1e2))
    lcol = [RC(nrm(lr[l])) for l in range(len(lr))]; lw_ = [0.8 + 0.6 * abs(lr[l]) for l in range(len(lr))]
    ab = int(d['cases'][ci][0])
    draw_sld(ax, c, line_col=lcol, line_lw=lw_, groups=cl, group_cols=[C_GRP] * 4, loads=False, highlight_bus=ab, label_fs=4.0, gen_names=False,
             breakers=False)
    l0_ = crit[ci, 0]; l40 = crit[ci, -1]
    for ll, nm_ in [(l0_, 'k0'), (l40, 'k40')]:
        mp = line_midpoint(c, ll)
        if mp is None: continue
        off = np.zeros(2) if l0_ != l40 else (np.array([-0.4, 0.0]) if nm_ == 'k0' else np.array([0.4, 0.0]))
        ax.plot(*(mp + off), ls='none', marker='D' if nm_ == 'k0' else '*', ms=4.5 if nm_ == 'k0' else 7.5,
                mfc='white' if nm_ == 'k0' else INK, mec=INK, mew=0.7, zorder=9)
    ax.set_title(f'bus {bus}, $A_{{\\rm c}}(40)/A_{{\\rm c}}(0)={AH[ci, -1] / AH[ci, 0]:.2f}$', fontsize=7.5)
    net_axes(ax); std_letter(fig, ax, tag)
for ax in (axs[1][0], axs[1][1]):
    ax.legend([Line2D([], [], marker='D', ls='', mfc='white', mec=INK, ms=4), Line2D([], [], marker='*', ls='', color=INK, ms=6.5)],
              [r'critical line, $\kappa=0$', r'critical line, $\kappa=40$'], loc='upper center', bbox_to_anchor=(0.5, 0.02),
              fontsize=6, ncol=2, handletextpad=0.2, columnspacing=0.8)
cb = std_cbar(fig, axs[1][1], plt.cm.ScalarMappable(norm=nrm, cmap=RC), r'$|\delta F^\infty_\ell|/|\delta F_\ell(0)|$', ticks=[-2, -1, 0, 1, 2])
cb.set_ticklabels(['$10^{-2}$', '$10^{-1}$', '1', '10', '$10^{2}$'])
savefig(fig, 'fig6_structure')
print('sign agreement 39/118', round(ag39, 3), round(ag118, 3), 'internal share 39', np.round(s39[[0, -1], 0], 2),
      '118', np.round(s118[[0, -1], 0], 2), 'amplified', [round(np.mean(vals[g] > 1), 2) for g in (1, 2)])
