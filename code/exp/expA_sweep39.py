import os
"""Exp A: thresholds across attack locations and coupling strengths (IEEE 39). Feeds Figs 2, 8."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
buses = c['load_buses']; signs = [-1.0, 1.0]
kappas = np.array([0, 1, 2.5, 5, 10, 20, 40.0])
Ta, tau_p, T = 1.0, 0.5, 6.5
cases = [(b, s) for s in signs for b in buses]
nC, nK = len(cases), len(kappas)
A_lin_H = np.zeros((nC, nK)); A_lin_Pi = np.zeros((nC, nK)); A_lo = np.zeros((nC, nK)); A_up = np.zeros((nC, nK))
crit_line = np.zeros((nC, nK), int)
chi = np.zeros((nC, len(c['K']))); dF_qs = np.zeros_like(chi); ddF_qs = np.zeros_like(chi); dF_inf = np.zeros_like(chi)
t0 = time.time()
for ci, (b, s) in enumerate(cases):
    pat = np.zeros(N); pat[b] = s
    for ki, k in enumerate(kappas):
        LA = LinearAnalysis(c, H, w, k, 'H', T=6.0, dt=1e-3); LA.unit_response(pat, Ta); LA.gamma()
        A_lin_H[ci, ki], crit_line[ci, ki] = LA.A_lin(tau_p, return_line=True)
        A_lo[ci, ki], A_up[ci, ki] = LA.bounds(tau_p)
        if k > 0:
            LP = LinearAnalysis(c, H, w, k, 'Pi', T=6.0, dt=1e-3); LP.unit_response(pat, Ta)
            A_lin_Pi[ci, ki] = LP.A_lin(tau_p)
        else:
            A_lin_Pi[ci, ki] = A_lin_H[ci, ki]
    dP = pat.copy(); dP = dP - c['D'] * dP.sum() / c['D'].sum()
    dF_qs[ci], ddF_qs[ci], chi[ci] = ho_ptdf_sensitivity(c, H, w, dP)
    dF_inf[ci] = strong_coupling_limit(c, H, w, dP)
    print(f'linear {ci+1}/{nC} {time.time()-t0:.0f}s', flush=True)
# simulation thresholds
S = nC * nK
KK = np.tile(kappas, nC); CI = np.repeat(np.arange(nC), nK)
pats = np.zeros((S, N))
for n, ci in enumerate(CI):
    pats[n, cases[ci][0]] = cases[ci][1]
Al = A_lin_H.ravel()
W = np.ones((S, len(H)))
A_sim_H = acrit_sim(c, H, 'H', KK, W, pats, np.full(S, Ta), np.full(S, tau_p), 0.7 * Al, 1.4 * Al, iters=9, T=T)
print(f'sim H done {time.time()-t0:.0f}s', flush=True)
A_sim_S = acrit_sim(c, H, 'S', KK, W, pats, np.full(S, Ta), np.full(S, tau_p), 0.7 * Al, 1.4 * Al, iters=9, T=T)
print(f'sim S done {time.time()-t0:.0f}s', flush=True)
Alp = A_lin_Pi.ravel()
A_sim_Pi = acrit_sim(c, H, 'Pi', KK, W, pats, np.full(S, Ta), np.full(S, tau_p), 0.7 * Alp, 1.4 * Alp, iters=9, T=T)
print(f'sim Pi done {time.time()-t0:.0f}s', flush=True)
import os
save(os.environ.get('PAPER_OUT', 'expA_sweep39'), kappas=kappas, cases=np.array(cases), A_lin_H=A_lin_H, A_lin_Pi=A_lin_Pi, A_lo=A_lo, A_up=A_up,
     crit_line=crit_line, chi=chi, dF_qs=dF_qs, ddF_qs=ddF_qs, dF_inf=dF_inf,
     A_sim_H=A_sim_H.reshape(nC, nK), A_sim_S=A_sim_S.reshape(nC, nK), A_sim_Pi=A_sim_Pi.reshape(nC, nK),
     clusters=np.array(cl), H=np.array(H))
print('saved', flush=True)
