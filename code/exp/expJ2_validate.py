import os
"""Exp J2: simulate the worst-case attack at each gain (IEEE 39) to validate the certified design curve."""
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
d = load('expJ_design_case39'); ks = d['ks']; cases = d['cases']
c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
# worst case per gain plus, for each gain, every case whose A_lo lies within 5% of the worst case
rows = []
for j in range(len(ks)):
    m = np.nanmin(d['Alo'][:, j])
    for i in np.where(d['Alo'][:, j] <= 1.05 * m)[0]: rows.append((i, j))
S = len(rows)
KK = np.array([ks[j] for i, j in rows]); pats = np.zeros((S, N))
for s, (i, j) in enumerate(rows): pats[s, int(cases[i][0])] = cases[i][1]
Al = np.array([d['Alin'][i, j] for i, j in rows])
A = acrit_sim(c, H, 'H', KK, np.ones((S, len(H))), pats, np.full(S, 1.0), np.full(S, 0.5), 0.7 * Al, 1.4 * Al, iters=9, T=7.0)
Asim = np.full((len(cases), len(ks)), np.nan)
for s, (i, j) in enumerate(rows): Asim[i, j] = A[s]
wc = np.nanmin(Asim, 0)
save('expJ_validate_case39', ks=ks, Asim=wc, Asim_all=Asim)
print('worst simulated', np.round(wc, 4)); print('worst Alo', np.round(np.nanmin(d['Alo'], 0), 4))
