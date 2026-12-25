"""Fig. 7 (TCAS-I): attack duration, attack waveform, stress indices and gain design (IEEE 39)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from figstyle import *
from exputil import *
from matplotlib.lines import Line2D

fig, axs = std_grid(2)

# (a) strength--duration curves (bus 16, kappa = 10)
ax = axs[0][0]; d = load('expE_durdelay39'); Tas, taus = d['Tas'], list(d['taus']); c = setup('case39'); P16 = c['Pd'][list(c['labels']).index(16)]
for tp, mk, col, ls in [(0.0, 'o', INK, '-'), (0.2, 's', C_PI, '--'), (0.5, '^', C_H, '-'), (1.0, 'D', C_S, '-.')]:
    j = taus.index(tp); ax.loglog(Tas, d['A_sim'][1, :, j], color=col, ls=ls, lw=1.0, marker=mk, ms=3.4, mfc='white', mec=col, mew=0.8, label=f'$\\tau_{{\\rm p}}={tp:g}$ s')
ax.axhline(P16, color=C_LIM, lw=0.8, ls=':'); ax.text(0.047, P16 * 0.92, 'bus load', color=C_LIM, fontsize=7, ha='left', va='top')
ax.set_xlim(0.043, 6); ax.set_ylim(0.3, 400); logticks(ax.yaxis, [1, 10, 100]); logticks(ax.xaxis, [0.1, 1, 5])
ax.set_xlabel(r'Attack duration $T_{\rm a}$ (s)'); ax.set_ylabel(r'Simulated $A_{\rm c}$ (p.u.)'); ax.legend(loc='upper right', fontsize=7, ncol=1)
std_letter(fig, ax, 'a')

# (b) pulse, worst switching attack and bound for every waveform (kappa = 10)
ax = axs[0][1]; w = load('expT_wave39'); j = list(w['kappas']).index(10.0); lab = c['labels']; o = np.argsort(w['A_rect'][:, j]); x = np.arange(len(o))
ax.plot(x, w['A_rect'][o, j], ls='none', marker='o', ms=3.6, mfc='white', mec=INK, mew=0.8, label='1-s pulse, $\\tau_{\\rm p}=0.5$ s')
ax.plot(x, w['A_sim'][o, j], ls='none', marker='s', ms=3.4, mfc=C_S, mec=C_S, label='switching, $\\tau_{\\rm p}=0.5$ s')
ax.plot(x, w['A_sim_tp0'][o, j], ls='none', marker='^', ms=3.6, mfc='white', mec=C_PI, mew=0.8, label='switching, $\\tau_{\\rm p}=0$')
ax.plot(x, w['A_wc'][o, j], color=C_H, lw=1.2, drawstyle='steps-mid', label='certified, all waveforms')
ax.set_yscale('log'); ax.set_ylim(0.025, 30); logticks(ax.yaxis, [0.1, 1, 10]); ax.set_xticks(x[::2]); ax.set_xticklabels([str(lab[w['buses'][i]]) for i in o[::2]]); ax.set_xlim(-0.6, len(o) - 0.4)
ax.set_xlabel('Attacked bus (sorted by pulse onset)'); ax.set_ylabel(r'Critical amplitude (p.u.)'); ax.legend(loc='upper left', fontsize=7, ncol=2, columnspacing=0.8, handletextpad=0.4)
std_letter(fig, ax, 'b')

# (c) ROC curves of the stress indices (600 random scenarios)
ax = axs[1][0]; f = load('expF_predict39'); ix = load('expT_index39'); y = f['ntrip'] > 0; A = f['rows'][:, 6]


def roc(s):
    q = np.argsort(-s); ys = y[q]; t = np.concatenate([[0], np.cumsum(ys) / ys.sum()]); p = np.concatenate([[0], np.cumsum(~ys) / (~ys).sum()])
    return p, t, np.trapezoid(t, p)


for s_, nm, col, ls, lw in [(A / f['f_A_lin'], r'$A/A_{\rm lin}$', C_H, '-', 1.4), (ix['sustained'], 'sustained loading', INK, '--', 1.0), (f['f_qs'], 'settled loading', C_PI, '-.', 1.0),
                            (f['f_peak'], 'peak flow / margin', C_S, '-', 0.9), (f['f_spec'], r'$A/\lambda_2$', INK2, ':', 1.1)]:
    p, t, a = roc(s_); ax.plot(p, t, color=col, ls=ls, lw=lw, label=f'{nm} ({a:.3f})'); print(nm, 'AUC', round(a, 4))
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.5); ax.set_xlim(-0.015, 1); ax.set_ylim(-0.01, 1.04)
ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate'); ax.legend(loc='lower right', fontsize=7, handlelength=2.0, title='Index (AUC)', title_fontsize=7)
std_letter(fig, ax, 'c')

# (d) certified level over the 38 single-bus attacks against the gain
ax = axs[1][1]; g = load('expJ_design_case39'); r = load('expJ3_refine'); v = load('expJ_validate_case39'); ks = g['ks']; xk = np.where(ks == 0, 0.25, ks); Alo = g['Alo']
ax.plot(xk, np.median(Alo, 0), color=C_S, lw=1.1, ls='--', marker='s', ms=2.8, mfc='white', label=r'median $A_{\rm lo}$')
ax.plot(xk, Alo.min(0), color=C_H, lw=1.3, label=r'guaranteed level $\min_aA_{\rm lo}$')
ax.plot(np.where(v['ks'] == 0, 0.25, v['ks']), v['Asim'], ls='none', marker='o', ms=3.6, mfc='white', mec=INK, mew=0.8, label=r'simulated $\min_aA_{\rm c}$')
wf = r['Alo_ref'].min(0); jf = int(np.argmax(wf)); ax.plot([r['kf'][jf]], [wf[jf]], ls='none', marker='*', ms=9, color=INK, zorder=6, label=r'$\kappa_{\rm opt}$')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xticks([0.25, 1, 10, 80]); ax.set_xticklabels(['0', '1', '10', '80']); ax.minorticks_off(); ax.set_ylim(0.15, 6); logticks(ax.yaxis, [0.2, 0.5, 1, 2, 5])
ax.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); ax.set_ylabel('Attack amplitude (p.u.)'); ax.legend(loc='upper left', fontsize=7, ncol=2, columnspacing=0.8)
std_letter(fig, ax, 'd')
print('opt', r['kf'][jf], wf[jf], 'worst at 0', Alo.min(0)[0], 'median', np.median(Alo, 0)[[0, -1]])
savefig(fig, 'fig8_attacks')
