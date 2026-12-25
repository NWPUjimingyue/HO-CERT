"""Exp R: validation on public real transmission-grid data.

Grids (pandapower / MATPOWER distributions, converted by data/convert_realgrids.py):
  gb29     -- 29-bus reduced model of the Great Britain transmission system (50 Hz)
  pegase89 -- 89-bus part of the European high-voltage grid from the PEGASE project (50 Hz)
Usage: python expR_realgrids.py gb29|pegase89 [all|linsim|bounds] [n_bound_buses]
  all     -- everything in one process (used for gb29)
  linsim  -- first-order thresholds, HO-PTDF, simulated onsets and cascades (no certified bounds)
  bounds  -- certified bounds at kappa = 0 and 10 for n evenly spaced load buses, saved to expR_<grid>_bounds
The two PEGASE parts run in parallel and are merged by merge_expR.py.
"""
import os
import sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *

name = sys.argv[1] if len(sys.argv) > 1 else 'gb29'
PART = sys.argv[2] if len(sys.argv) > 2 else 'all'
NBND = int(sys.argv[3]) if len(sys.argv) > 3 else 0
DT = {'gb29': 2.5e-4, 'pegase89': 5e-4}[name]      # stiff short branches need a smaller RK4 step
t0 = time.time()
c = setup(name); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
buses = [i for i in range(N) if c['Pd'][i] > 0]
kappas = np.array([0, 2.5, 10, 40.0]); Ta, tau_p = 1.0, 0.5
nB, nK = len(buses), len(kappas)
A_lin = np.zeros((nB, nK)); A_lin_Pi = np.zeros((nB, nK)); crit = np.zeros((nB, nK), int)
A_lo = np.full((nB, nK), np.nan); A_up = np.full((nB, nK), np.nan)
L = len(c['K'])
chi = np.zeros((nB, L)); dFqs = np.zeros((nB, L)); ddFqs = np.zeros((nB, L)); dFinf = np.zeros((nB, L))
if PART == 'bounds':
    sub = np.unique(np.linspace(0, nB - 1, NBND).round().astype(int))
    for bi in sub:
        pat = np.zeros(N); pat[buses[bi]] = -1.0
        for ki in (0, 2):
            LA = LinearAnalysis(c, H, w, kappas[ki], 'H', T=6.0, dt=DT); LA.unit_response(pat, Ta); LA.A_lin(tau_p)
            LA.gamma(); A_lo[bi, ki], A_up[bi, ki] = LA.bounds(tau_p)
        print(f'{name} bounds bus {bi} {time.time() - t0:.0f}s', flush=True)
    save(f'expR_{name}_bounds', buses=np.array(buses), kappas=kappas, A_lo=A_lo, A_up=A_up, sub=sub)
    sys.exit(0)
for bi, b in enumerate(buses):
    pat = np.zeros(N); pat[b] = -1.0
    for ki, k in enumerate(kappas):
        LA = LinearAnalysis(c, H, w, k, 'H', T=6.0, dt=DT); LA.unit_response(pat, Ta)
        A_lin[bi, ki], crit[bi, ki] = LA.A_lin(tau_p, return_line=True)
        if ki in (0, 2) and PART == 'all':
            LA.gamma(); A_lo[bi, ki], A_up[bi, ki] = LA.bounds(tau_p)
        if k > 0:
            LP = LinearAnalysis(c, H, w, k, 'Pi', T=6.0, dt=DT); LP.unit_response(pat, Ta); A_lin_Pi[bi, ki] = LP.A_lin(tau_p)
        else:
            A_lin_Pi[bi, ki] = A_lin[bi, ki]
    dP = pat - c['D'] * pat.sum() / c['D'].sum()
    dFqs[bi], ddFqs[bi], chi[bi] = ho_ptdf_sensitivity(c, H, w, dP)
    dFinf[bi] = strong_coupling_limit(c, H, w, dP)
    print(f'{name} lin {bi + 1}/{nB} {time.time() - t0:.0f}s', flush=True)

S = nB * nK
KK = np.tile(kappas, nB); BI = np.repeat(np.arange(nB), nK)
pats = np.zeros((S, N)); pats[np.arange(S), np.array(buses)[BI]] = -1.0
Al = A_lin[BI, np.tile(np.arange(nK), nB)]
Wm = np.ones((S, len(H)))
A_sim = {}
for kind in ['H', 'S']:
    A_sim[kind] = acrit_sim(c, H, kind, KK, Wm, pats, np.full(S, Ta), np.full(S, tau_p), 0.85 * Al, 1.15 * Al,
                            iters=7, T=6.5, dt=DT).reshape(nB, nK)
    print(f'{name} sim {kind} {time.time() - t0:.0f}s', flush=True)

A0 = A_sim['H'][:, 0]
Acom = np.repeat(1.5 * A0, nK)
casc = {}
for kind in ['H', 'S']:
    for sup in [False, True]:
        o = Batch(c, H, kind, dt=DT).run(KK, Wm, Acom, pats, Ta=np.full(S, Ta), tau_p=np.full(S, tau_p), T=10.0,
                                         supervise=sup, tau_s=0.1)
        casc[f'{kind}_{int(sup)}_ntrip'] = o['ntrip'].reshape(nB, nK)
        casc[f'{kind}_{int(sup)}_LL'] = o['LL'].reshape(nB, nK)
        casc[f'{kind}_{int(sup)}_first'] = o['first_trip'].reshape(nB, nK)
        casc[f'{kind}_{int(sup)}_tript'] = o['trip_t'].reshape(nB, nK, -1)
print(f'{name} casc {time.time() - t0:.0f}s', flush=True)

# line classes relative to the coordination groups
memb = -np.ones(N, int)
for gi, g in enumerate(cl):
    memb[g] = gi
cls = np.array([2 if (memb[a] < 0 and memb[b] < 0) else (0 if memb[a] == memb[b] else 1)
                for a, b in zip(c['src'], c['dst'])])          # 0 internal, 1 boundary, 2 outside
save(f'expR_{name}', buses=np.array(buses), kappas=kappas, A_lin=A_lin, A_lin_Pi=A_lin_Pi, crit=crit,
     A_lo=A_lo, A_up=A_up, A_sim_H=A_sim['H'], A_sim_S=A_sim['S'], chi=chi, dFqs=dFqs, ddFqs=ddFqs, dFinf=dFinf,
     clusters=np.array(cl), line_class=cls, src=c['src'], dst=c['dst'], F0=c['F0'], C=c['C'], radial=c['radial'],
     margin=c['margin'], dt=DT, **casc)
print(f'{name} saved {time.time() - t0:.0f}s', flush=True)
