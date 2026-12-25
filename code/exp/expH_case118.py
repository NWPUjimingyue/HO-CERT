import os
"""Exp H: IEEE 118-bus generalisation. Feeds Fig 9."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
t0 = time.time()
c = setup('case118'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
buses = c['load_buses']; kappas = np.array([0, 2.5, 10, 40.0]); Ta, tau_p = 1.0, 0.5
nB, nK = len(buses), len(kappas)
A_lin = np.zeros((nB, nK)); A_lin_Pi = np.zeros((nB, nK)); crit = np.zeros((nB, nK), int)
chi = np.zeros((nB, len(c['K']))); dFqs = np.zeros_like(chi); ddFqs = np.zeros_like(chi); dFinf = np.zeros_like(chi)
for bi, b in enumerate(buses):
    pat = np.zeros(N); pat[b] = -1.0
    for ki, k in enumerate(kappas):
        LA = LinearAnalysis(c, H, w, k, 'H', T=6.0, dt=2e-3); LA.unit_response(pat, Ta)
        A_lin[bi, ki], crit[bi, ki] = LA.A_lin(tau_p, return_line=True)
        if k > 0:
            LP = LinearAnalysis(c, H, w, k, 'Pi', T=6.0, dt=2e-3); LP.unit_response(pat, Ta); A_lin_Pi[bi, ki] = LP.A_lin(tau_p)
        else:
            A_lin_Pi[bi, ki] = A_lin[bi, ki]
    dP = pat - c['D'] * pat.sum() / c['D'].sum()
    dFqs[bi], ddFqs[bi], chi[bi] = ho_ptdf_sensitivity(c, H, w, dP)
    dFinf[bi] = strong_coupling_limit(c, H, w, dP)
    if bi % 5 == 0: print(f'lin {bi}/{nB} {time.time()-t0:.0f}s', flush=True)
# certified bounds on a subset
rng = np.random.default_rng(1)
sub = np.sort(rng.choice(nB, 18, replace=False))
A_lo = np.full((nB, nK), np.nan)
for bi in sub:
    pat = np.zeros(N); pat[buses[bi]] = -1.0
    for ki in [0, 2]:
        LA = LinearAnalysis(c, H, w, kappas[ki], 'H', T=6.0, dt=2e-3); LA.unit_response(pat, Ta); LA.gamma()
        A_lo[bi, ki] = LA.bounds(tau_p)[0]
print(f'cert done {time.time()-t0:.0f}s', flush=True)
# simulation thresholds on subset of 30 buses
simsub = np.sort(rng.choice(nB, 30, replace=False))
S = len(simsub) * nK
KK = np.tile(kappas, len(simsub)); BI = np.repeat(simsub, nK)
pats = np.zeros((S, N)); pats[np.arange(S), np.array(buses)[BI]] = -1.0
Al = A_lin[BI, np.tile(np.arange(nK), len(simsub))]
Wm = np.ones((S, len(H)))
A_sim_H = acrit_sim(c, H, 'H', KK, Wm, pats, np.full(S, Ta), np.full(S, tau_p), 0.7 * Al, 1.4 * Al, iters=8, T=6.5)
print(f'sim H {time.time()-t0:.0f}s', flush=True)
A_sim_S = acrit_sim(c, H, 'S', KK, Wm, pats, np.full(S, Ta), np.full(S, tau_p), 0.7 * Al, 1.4 * Al, iters=8, T=6.5)
print(f'sim S {time.time()-t0:.0f}s', flush=True)
# cascades at 1.5 x A_sim(H,kappa=0) for each bus, across kappa, with/without supervision, H and S
A0 = A_sim_H.reshape(len(simsub), nK)[:, 0]
Acom = np.repeat(1.5 * A0, nK)
casc = {}
for kind in ['H', 'S']:
    for sup in [False, True]:
        o = Batch(c, H, kind).run(KK, Wm, Acom, pats, Ta=np.full(S, Ta), tau_p=np.full(S, tau_p), T=10.0, supervise=sup, tau_s=0.1)
        casc[f'{kind}_{int(sup)}_ntrip'] = o['ntrip'].reshape(len(simsub), nK)
        casc[f'{kind}_{int(sup)}_LL'] = o['LL'].reshape(len(simsub), nK)
        casc[f'{kind}_{int(sup)}_first'] = o['first_trip'].reshape(len(simsub), nK)
print(f'casc {time.time()-t0:.0f}s', flush=True)
save('expH_case118', buses=np.array(buses), kappas=kappas, A_lin=A_lin, A_lin_Pi=A_lin_Pi, crit=crit, chi=chi,
     dFqs=dFqs, ddFqs=ddFqs, dFinf=dFinf, sub=sub, A_lo=A_lo, simsub=simsub,
     A_sim_H=A_sim_H.reshape(len(simsub), nK), A_sim_S=A_sim_S.reshape(len(simsub), nK), clusters=np.array(cl), **casc)
print('saved')
