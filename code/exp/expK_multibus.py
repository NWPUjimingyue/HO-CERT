import os
"""Exp K: coordinated two-bus set-point attacks (IEEE 39). Budget-normalised patterns ||e||_1 = 1, so A is the total
manipulated power. Same-sign pairs (joint demand increase) and opposite-sign pairs (transfer attacks). Feeds Fig 12."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from itertools import combinations
from exputil import *
t0 = time.time()
c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
LB = list(c['load_buses']); ks = [0.0, 10.0, 40.0]
pats, meta = [], []
for a, b in combinations(LB, 2):
    for sa, sb, kind in [(-1, -1, 0), (-1, 1, 1), (1, -1, 1)]:
        e = np.zeros(N); e[a] = 0.5 * sa; e[b] = 0.5 * sb
        pats.append(e); meta.append((a, b, sa, sb, kind))
pats = np.array(pats); meta = np.array(meta)
Alin = np.full((len(pats), len(ks)), np.nan)
for j, k in enumerate(ks):
    for i in range(len(pats)):
        Alin[i, j] = a_lin(c, H, w, k, 'H', pats[i], 1.0, 0.5, T=6.5)['A_lin']
    print(f'kappa {k} done {time.time()-t0:.0f}s', flush=True)
    save('expK_multibus39', ks=np.array(ks), meta=meta, Alin=Alin, labels=np.array(c['labels']))
# certified bounds and simulation for the 6 weakest patterns per gain
sel = sorted(set(int(i) for j in range(len(ks)) for i in np.argsort(Alin[:, j])[:6]))
rows = [(i, j) for i in sel for j in range(len(ks))]
Alo = np.full_like(Alin, np.nan); Aup = np.full_like(Alin, np.nan)
for i, j in rows:
    r = a_lin(c, H, w, ks[j], 'H', pats[i], 1.0, 0.5, T=6.5, certified=True); Alo[i, j], Aup[i, j] = r['A_lo'], r['A_up']
print(f'certificates done {time.time()-t0:.0f}s', flush=True)
S = len(rows); KK = np.array([ks[j] for i, j in rows]); P = np.array([pats[i] for i, j in rows]); Al = np.array([Alin[i, j] for i, j in rows])
A = acrit_sim(c, H, 'H', KK, np.ones((S, len(H))), P, np.full(S, 1.0), np.full(S, 0.5), 0.7 * Al, 1.4 * Al, iters=11, T=7.0)
Asim = np.full_like(Alin, np.nan)
for s, (i, j) in enumerate(rows): Asim[i, j] = A[s]
save('expK_multibus39', ks=np.array(ks), meta=meta, Alin=Alin, Alo=Alo, Aup=Aup, Asim=Asim, labels=np.array(c['labels']),
     clusters=np.array([list(x) for x in cl], dtype=object))
print('saved', f'{time.time()-t0:.0f}s')
