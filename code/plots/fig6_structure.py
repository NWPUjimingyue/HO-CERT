"""Fig. 6: structural mechanism (HO-PTDF prediction, settled flows of H by line class against the gain, maps of the flow shift at kappa = 40)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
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
ax.set_xlim(-0.22 * xl, xl); ax.set_ylim(-0.3 * yl, 1.75 * yl)
ax.plot([-1, 2], [-1, 2], color=INK2, lw=0.7, ls='--', zorder=1)
ax.set_xlabel(r'Predicted $-\xi_{\ell_{\rm c}}/|\delta F_{\ell_{\rm c}}|$'); ax.set_ylabel(r'Observed initial slope of $\ln A_{\rm c}$')
ag39 = np.mean((pred > 0) == (obs > 0)); ag118 = np.mean((p1[ok] > 0) == (o1[ok] > 0))
ax.legend([Line2D([], [], marker='o', ls='', color=C_H, ms=3.4), Line2D([], [], marker='^', ls='', color=C_S, ms=3.4),
           Line2D([], [], marker='o', ls='', mfc='white', mec=INK, ms=3.6), Line2D([], [], color=INK2, lw=0.7, ls='--')],
          ['IEEE 39', 'IEEE 118', 'wrong sign', 'equality'], loc='upper left', bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=0.8, handlelength=1.4, fontsize=7, handletextpad=0.3)
std_letter(fig, ax, 'a')


# class shares of the critical lines (reported in the text)
def shares_of(cls, cr, nk):
    return np.array([[np.mean(cls[cr[:, j]] == q) for q in range(3)] for j in range(nk)])


s39 = shares_of(cls39, crit, len(k)); s118 = shares_of(cls118, cr1, len(h['kappas']))

# (b) settled flows of the higher-order model by line class: root-mean-square change of each class against the gain, four grids
ax = axs[0][1]
st = load('expT_struct'); LSG = {'case39': '-', 'case118': '--', 'gb29': '-.', 'pegase89': ':'}; MKC = ['o', 's', '^']; CLR = [C_H, C_S, INK]
for g_, ls_ in LSG.items():
    F_, ks_, cl_ = st[f'{g_}_F_H'], st[f'{g_}_ks'], st[f'{g_}_cls']; xk = np.where(ks_ == 0, 0.25, ks_)
    for q in range(3):
        if not (cl_ == q).any(): continue
        rms = np.sqrt((F_[:, cl_ == q] ** 2).mean((1, 2))); ax.plot(xk, rms / rms[0], color=CLR[q], ls=ls_, lw=1.0)
        print(g_, CLN[q], 'rms ratio at 10, 40, 1000:', np.round([np.interp(v, ks_, rms / rms[0]) for v in (10, 40, 1000)], 3), 'max', (rms / rms[0]).max().round(3))
ax.axhline(1, color=INK2, lw=0.5); ax.set_xscale('log'); ax.set_xlim(0.25, 1000); ax.set_ylim(0, 1.75); ax.set_yticks([0, 0.5, 1])
ax.set_xticks([0.25, 1, 10, 100, 1000]); ax.set_xticklabels(['0', '1', '10', '100', '1000']); ax.minorticks_off()
ax.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); ax.set_ylabel(r'RMS of $\delta F_\ell(\kappa)$ / value at $\kappa=0$')
lg = ax.legend([Line2D([], [], color=CLR[q], lw=1.4) for q in range(3)], CLN, loc='upper left', fontsize=7, handlelength=1.4)
ax.add_artist(lg)
ax.legend([Line2D([], [], color=INK2, lw=1.0, ls=v) for v in LSG.values()], ['IEEE 39', 'IEEE 118', 'GB 29', 'PEGASE 89'], loc='upper right', fontsize=7, ncol=2, columnspacing=0.8, handlelength=2.0)
std_letter(fig, ax, 'b')

# (c), (d) single-line diagrams of the change of the settled flow magnitude of H between kappa = 0 and 40
nrm = Normalize(-0.4, 0.4); RC = DIV_LINE; F39 = st['case39_F_H']; j40 = int(np.argmin(np.abs(st['case39_ks'] - 40))); b39 = [int(x) for x in st['case39_buses']]
for (bus, tag, keep), ax in zip([(4, 'c', {3, 4, 14, 16, 39}), (23, 'd', {16, 21, 22, 23, 24})], [axs[1][0], axs[1][1]]):
    ci = [i for i, (b, s_) in enumerate(d['cases']) if lab[int(b)] == bus and s_ < 0][0]; ab = int(d['cases'][ci][0]); ib = b39.index(ab)
    ch = np.abs(F39[j40, :, ib]) - np.abs(F39[0, :, ib])
    lcol = [RC(nrm(v)) if abs(v) > 0.01 else '#9a9a9a' for v in ch]; lw_ = [0.6 + 7 * min(abs(v), 0.4) for v in ch]
    draw_sld(ax, c, line_col=lcol, line_lw=lw_, groups=cl, group_cols=[C_GRP] * 4, loads=False, highlight_bus=ab, labels=keep, label_fs=7, gen_names=False,
             breakers=False)
    l0_ = crit[ci, 0]; l40 = crit[ci, -1]
    for ll, nm_ in [(l0_, 'k0'), (l40, 'k40')]:
        mp = line_midpoint(c, ll)
        if mp is None: continue
        off = np.zeros(2) if l0_ != l40 else (np.array([-0.4, 0.0]) if nm_ == 'k0' else np.array([0.4, 0.0]))
        ax.plot(*(mp + off), ls='none', marker='D' if nm_ == 'k0' else '*', ms=4.5 if nm_ == 'k0' else 8,
                mfc='white' if nm_ == 'k0' else INK, mec=INK, mew=0.7, zorder=9)
    ax.set_title(f'attack at bus {bus}, $A_{{\\rm c}}(40)/A_{{\\rm c}}(0)={AH[ci, -1] / AH[ci, 0]:.2f}$', fontsize=8.5)
    print('bus', bus, 'largest relief', ch.min().round(3), 'largest increase', ch.max().round(3), 'lines', [(lab[c['src'][q]], lab[c['dst'][q]], round(ch[q], 3)) for q in np.argsort(-np.abs(ch))[:6]],
          'critical', (lab[c['src'][l0_]], lab[c['dst'][l0_]]), (lab[c['src'][l40]], lab[c['dst'][l40]]))
    net_axes(ax); std_letter(fig, ax, tag)
for ax in (axs[1][0], axs[1][1]):
    ax.legend([Line2D([], [], marker='D', ls='', mfc='white', mec=INK, ms=4), Line2D([], [], marker='*', ls='', color=INK, ms=6.5)],
              [r'critical line, $\kappa=0$', r'critical line, $\kappa=40$'], loc='upper center', bbox_to_anchor=(0.5, 0.02),
              fontsize=7, ncol=2, handletextpad=0.2, columnspacing=0.8)
std_cbar(fig, axs[1][1], plt.cm.ScalarMappable(norm=nrm, cmap=RC), r'$|\delta F_\ell(40)|-|\delta F_\ell(0)|$', ticks=[-0.4, -0.2, 0, 0.2, 0.4])
savefig(fig, 'fig6_structure')
print('sign agreement 39/118', round(ag39, 3), round(ag118, 3), 'internal share 39', np.round(s39[[0, -1], 0], 2), '118', np.round(s118[[0, -1], 0], 2))
