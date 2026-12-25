"""Fig. 3: validation of the theory on IEEE 39 (envelope and timer, certified brackets, accuracy of A_lin, tightness of the bounds)."""
import os
import sys
_d = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_d, os.path.join(_d, '..', '..')]
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from figstyle import *
from exputil import *
from matplotlib.colors import LogNorm, TwoSlopeNorm, ListedColormap
from matplotlib.lines import Line2D

d = load('expA_sweep39'); c = setup('case39'); lab = c['labels']; cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
k = d['kappas']; AH, AS, AP = d['A_sim_H'], d['A_sim_S'], d['A_sim_Pi']; AL, Alo, Aup = d['A_lin_H'], d['A_lo'], d['A_up']
cases = [(int(b), int(s)) for b, s in d['cases']]; nk = len(k)
KT = ['0', '1', '2.5', '5', '10', '20', '40']

fig, axs = std_grid(2)

# (a) certified envelope and envelope-driven relay timer for one attack (the standard panel split in two)
b0 = axs[0][0].get_position(); axs[0][0].remove(); hq = b0.height * 0.27; gap = b0.height * 0.04
axa = fig.add_axes([b0.x0, b0.y0 + hq + gap, b0.width, b0.height - hq - gap]); axq = fig.add_axes([b0.x0, b0.y0, b0.width, hq], sharex=axa)
bi = lab.tolist().index(16); kap = 5.0
pat = np.zeros(N); pat[bi] = -1.0
LA = LinearAnalysis(c, H, w, kap, 'H', T=6.0, dt=1e-3); LA.unit_response(pat, 1.0); LA.gamma()
Alo_e, _ = LA.bounds(0.5); Aex = Alo_e * 0.999
e = LA.eta(Aex)
l = int(np.argmax(np.abs(LA.f1).max(0) / c['margin'] * (~c['radial'])))
o = Batch(c, H, 'H').run(np.array([kap]), np.ones((1, len(H))), np.array([Aex]), pat[None], Ta=np.array([1.0]), tau_p=np.array([1e9]),
                         T=6.5, t0=0.5, record=['F'], C_override=np.full((1, len(c['K'])), 1e9))
tt = o['rec_t'] - 0.5; F = o['F'][:, 0, l]; tl = LA.t; Cn = c['C'][l]
Flin = c['F0'][l] + Aex * LA.f1[:, l]
axa.plot(tl, (np.abs(Flin) + e[l]) / Cn, color=C_H, lw=0.7, ls=(0, (3, 1.5)), label=r'envelope $|F^0_\ell+Af_\ell|\pm\eta_\ell$')
axa.plot(tl, (np.abs(Flin) - e[l]) / Cn, color=C_H, lw=0.7, ls=(0, (3, 1.5)))
axa.plot(tl, np.abs(Flin) / Cn, color=C_H, lw=1.0, label=r'first order $|F^0_\ell+Af_\ell|$')
axa.plot(tt, np.abs(F) / Cn, color=INK, lw=0.8, ls=(0, (1, 1)), label='nonlinear simulation')
axa.axhline(1, color=C_RED, lw=0.8)
over = np.abs(Flin) >= Cn
axa.fill_between(tl, 0.76, 0.772, where=over, color=C_RED, lw=0, step='mid')
axa.text(5.95, 0.993, r'pick-up $C_\ell$', color=C_RED, ha='right', va='top', fontsize=6)
axa.text(2.7, 0.775, 'overload intervals', color=C_RED, ha='left', va='bottom', fontsize=5.8)
axa.set_xlim(0, 6); axa.set_ylim(0.75, 1.16); axa.set_yticks([0.8, 0.9, 1.0, 1.1])
plt.setp(axa.get_xticklabels(), visible=False)
axa.set_ylabel(f'$|F_\\ell|/C_\\ell$, line {lab[c["src"][l]]}–{lab[c["dst"][l]]}')
axa.legend(loc='upper right', fontsize=5.5, handlelength=2.0, borderaxespad=0.15, labelspacing=0.15)
dt = LA.dt; q = np.zeros_like(tl); oU = (np.abs(Flin) + e[l]) >= Cn
for n in range(1, len(tl)):
    q[n] = q[n - 1] + dt if oU[n] else q[n - 1] * (1 - dt / 0.5)
axq.plot(tl, q / 0.5, color=C_H, lw=1.0)
axq.axhline(1, color=C_RED, lw=0.7, ls='--'); axq.set_ylim(0, 1.2); axq.set_yticks([0, 1])
axq.set_ylabel(r'$q^U_\ell/\tau_{\rm p}$'); axq.set_xlabel('Time after attack onset (s)')
axq.text(5.9, 0.45, f'peak {q.max() / 0.5:.2f}', ha='right', va='center', fontsize=6)
std_letter(fig, axa, 'a')

# (b) certified brackets for a monotone and a non-monotone attack
axc = axs[0][1]
x = np.arange(nk)
for (bus, sg), col, mk, txt in [((12, -1), C_H, 'o', 'bus 12, demand increase'), ((15, 1), C_S, 'D', 'bus 15, demand decrease')]:
    ci = cases.index((lab.tolist().index(bus), sg))
    up = np.where(np.isfinite(Aup[ci]), Aup[ci], np.nan)
    axc.plot(x, Alo[ci], color=col, lw=0.6, ls='--'); axc.plot(x, up, color=col, lw=0.6, ls='--')
    axc.plot(x, AL[ci], color=col, lw=1.0)
    axc.plot(x, AH[ci], ls='none', marker=mk, ms=3.6, mfc=col, mec=col)
    axc.plot(x, AS[ci], ls='none', marker='s', ms=5.6, mfc='none', mec=INK, mew=0.5)
    axc.text(x[-1] + 0.45, AH[ci, -1], txt.split(',')[0], fontsize=6, va='center', color=col)
axc.set_yscale('log'); logticks(axc.yaxis, [0.5, 1, 2, 4])
axc.set_xticks(x); axc.set_xticklabels(KT); axc.set_xlim(-0.4, nk + 1.2); axc.set_ylim(0.45, 6.5)
axc.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); axc.set_ylabel('Attack amplitude (p.u.)')
axc.legend(handles=[Line2D([], [], color=INK2, lw=0.6, ls='--', label=r'$A_{\rm lo}$, $A_{\rm up}$'),
                    Line2D([], [], color=INK2, lw=1.0, label=r'$A_{\rm lin}$'),
                    Line2D([], [], color=INK2, ls='none', marker='o', ms=3.6, label=r'$A_{\rm c}$ of $\mathcal{H}$'),
                    Line2D([], [], color=INK, ls='none', marker='s', ms=5.6, mfc='none', mew=0.5, label=r'$A_{\rm c}$ of $\mathcal{S}$')],
           loc='upper left', fontsize=5.7, ncol=2, columnspacing=0.8, handlelength=1.6)
std_letter(fig, axc, 'b')

# (c) accuracy of the first-order threshold: relative deviation from the simulated onset
axd = axs[1][0]
kk = np.repeat(k[None, :], len(AH), 0)
KCM = LinearSegmentedColormap.from_list('kblue', [BLUES(x) for x in np.linspace(0.35, 1.0, 12)])
res_s = 100 * (AL - AH) / AH
sc = axd.scatter(AH.ravel(), res_s.ravel(), c=np.maximum(kk.ravel(), 0.5), cmap=KCM, norm=LogNorm(0.5, 40), s=9, lw=0.3,
                 edgecolor=INK, zorder=3)
axd.axhline(0, color=INK2, lw=0.5, zorder=1)
axd.set_xscale('log'); axd.set_xlim(0.16, 4.6); axd.set_ylim(-0.42, 0.42)
logticks(axd.xaxis, [0.2, 0.5, 1, 2, 4])
axd.set_xlabel(r'Simulated $A_{\rm c}$ (p.u.)'); axd.set_ylabel(r'$(A_{\rm lin}-A_{\rm c})/A_{\rm c}$ (%)')
cbd = std_cbar(fig, axd, sc, r'$\kappa$ (p.u.)', ticks=[0.5, 1, 10, 40]); cbd.set_ticklabels(['0', '1', '10', '40']); cbd.ax.minorticks_off()
res = np.abs(res_s)
axd.text(0.04, 0.95, f'{res.size} onsets, max {res.max():.2f}%', transform=axd.transAxes, va='top', fontsize=6)
std_letter(fig, axd, 'c')

# (d) tightness of the certified bounds
axe = axs[1][1]
pos = np.arange(nk)
boxstrip(axe, [Alo[:, j] / AH[:, j] for j in range(nk)], pos - 0.2, C_H, width=0.32, marker='o')
boxstrip(axe, [(Aup[:, j] / AH[:, j]) for j in range(nk)], pos + 0.2, C_RED, width=0.32, marker='^')
axe.axhline(1, color=INK2, lw=0.6)
axe.set_xticks(pos); axe.set_xticklabels(KT); axe.set_xlabel(r'Coordination gain $\kappa$ (p.u.)'); axe.set_xlim(-0.6, nk - 0.4)
axe.set_ylabel(r'Bound / simulated $A_{\rm c}$'); axe.set_ylim(0.92, 1.12); axe.set_yticks([0.95, 1.0, 1.05, 1.1])
axe.legend(handles=[Line2D([], [], color=C_H, marker='o', ms=3, lw=1.2, label=r'$A_{\rm lo}/A_{\rm c}$'),
                    Line2D([], [], color=C_RED, marker='^', ms=3, lw=1.2, label=r'$A_{\rm up}/A_{\rm c}$')],
           loc='upper left', ncol=2, fontsize=5.8, columnspacing=0.9, handlelength=1.6)
std_letter(fig, axe, 'd')

savefig(fig, 'fig3_validation')
print('saved fig3_validation; peak timer', round(q.max() / 0.5, 3), 'A_lo', round(Alo_e, 3))
