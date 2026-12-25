import os
"""Parameter exploration: how clearly do the key phenomena show under different operating regimes?
Usage: explore_params.py load_scale alpha   -> prints one summary line, saves npz."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
from hogrid import Batch
ls, al = float(sys.argv[1]), float(sys.argv[2])
t0 = time.time()
c = setup('case39', load_scale=ls, alpha=al); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
LB = list(c['load_buses']); ks = [0, 5, 10, 20, 40]
cases = [(b, s) for b in LB for s in (-1.0, 1.0)]
Al = np.zeros((len(cases), len(ks))); Api = np.zeros(len(cases))
for i, (b, s) in enumerate(cases):
    e = np.zeros(N); e[b] = s
    for j, k in enumerate(ks):
        Al[i, j] = a_lin(c, H, w, k, 'H', e, 1.0, 0.5, T=6.5)['A_lin']
    Api[i] = a_lin(c, H, w, 10, 'Pi', e, 1.0, 0.5, T=6.5)['A_lin']
G = Al[:, -1] / Al[:, 0]
nonmono = np.mean([(np.any(np.diff(r) < -1e-3 * r[0]) and np.any(np.diff(r) > 1e-3 * r[0])) for r in Al])
# cascades above onset: H vs S, with and without supervision (kappa = 10 and 20, A = 1.5 and 2.5 A_lin)
rows = [(i, j, f) for i in range(len(cases)) for j in (2, 3) for f in (1.5, 2.5)]
S = len(rows); KK = np.array([ks[j] for i, j, f in rows]); Am = np.array([f * Al[i, j] for i, j, f in rows])
P = np.zeros((S, N))
for r, (i, j, f) in enumerate(rows): P[r, cases[i][0]] = cases[i][1]
W = np.ones((S, len(H))); res = {}
for kind in ['H', 'S']:
    for sup in [False, True]:
        o = Batch(c, H, kind).run(KK, W, Am, P, Ta=np.full(S, 1.0), tau_p=np.full(S, 0.5), T=10.0, supervise=sup, tau_s=0.1)
        res[(kind, sup)] = o['ntrip']
d_hs = np.mean(res[('H', False)] != res[('S', False)]); d_hs_sup = np.mean(res[('H', True)] != res[('S', True)])
sup_eff = np.mean(res[('H', True)] != res[('H', False)])
mean_trip = res[('H', False)].mean()
errPi = np.abs(Api / Al[:, 2] - 1).max()
print(f'ls={ls} a={al} | gain med {np.median(G):.2f} max {G.max():.2f} harm {np.mean(G < 1):.2f} nonmono {nonmono:.2f} | '
      f'Pi err {100*errPi:.2f}% | H!=S {d_hs:.2f} sup {d_hs_sup:.2f} | sup changes {sup_eff:.2f} | mean trips {mean_trip:.1f} | '
      f'Alin0 med {np.median(Al[:,0]):.2f} | {time.time()-t0:.0f}s', flush=True)
save(f'explore_{ls}_{al}', Al=Al, Api=Api, cases=np.array(cases), ks=np.array(ks),
     **{f'nt_{k}_{int(s)}': v for (k, s), v in res.items()})
