import os
"""Exp E: attack duration x protection delay. Feeds Fig 6."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
t0 = time.time()
c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
bus = int(sys.argv[1]) if len(sys.argv) > 1 else 15     # index of bus 16
Tas = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 1.0, 1.5, 2.2, 3.3, 5.0])
taus = np.array([0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
kappas = [0.0, 10.0]
pat = np.zeros(N); pat[bus] = -1.0
G = [(k, Ta, tp) for k in kappas for Ta in Tas for tp in taus]
A_lin = np.zeros(len(G)); A_lo = np.zeros(len(G)); A_up = np.zeros(len(G))
cache = {}
for n, (k, Ta, tp) in enumerate(G):
    key = (k, Ta)
    if key not in cache:
        LA = LinearAnalysis(c, H, w, k, 'H', T=Ta + 5.0, dt=1e-3); LA.unit_response(pat, Ta); LA.gamma(); cache[key] = LA
    LA = cache[key]
    A_lin[n] = LA.A_lin(tp)
    A_lo[n], A_up[n] = LA.bounds(tp)
print(f'lin done {time.time()-t0:.0f}s', flush=True)
S = len(G)
KK = np.array([g[0] for g in G]); TA = np.array([g[1] for g in G]); TP = np.array([g[2] for g in G])
fin = np.isfinite(A_lin)
lo = np.where(fin, 0.7 * A_lin, 1.0); hi = np.where(fin, 1.4 * A_lin, 50.0)
A_sim = np.full(S, np.inf)
# group by Ta to keep horizon short
for Ta in Tas:
    sel = np.where(TA == Ta)[0]
    A_sim[sel] = acrit_sim(c, H, 'H', KK[sel], np.ones((len(sel), len(H))), np.repeat(pat[None], len(sel), 0),
                           TA[sel], TP[sel], lo[sel], hi[sel], iters=9, T=0.5 + Ta + 5.0)
print(f'sim done {time.time()-t0:.0f}s', flush=True)
save('expE_durdelay39', Tas=Tas, taus=taus, kappas=np.array(kappas), A_lin=A_lin.reshape(2, len(Tas), len(taus)),
     A_lo=A_lo.reshape(2, len(Tas), len(taus)), A_up=A_up.reshape(2, len(Tas), len(taus)),
     A_sim=A_sim.reshape(2, len(Tas), len(taus)), bus=bus)
print('saved')
