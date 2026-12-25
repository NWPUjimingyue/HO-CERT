import os
"""Select the illustrative attack for Fig. 4: the case with the largest H-vs-S divergence in cascade size above the onset."""
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
rows = []
for s in [-1.0, 1.0]:
    for b in c['load_buses']:
        pat = np.zeros(N); pat[b] = s
        for k in [5.0, 10.0]:
            Al = a_lin(c, H, w, k, 'H', pat, 1.0, 0.5, T=6.0)['A_lin']
            for f in [1.5, 2.0]: rows.append((b, s, k, f, Al))
S = len(rows); KK = np.array([r[2] for r in rows]); Am = np.array([r[3] * r[4] for r in rows])
P = np.zeros((S, N))
for i, r in enumerate(rows): P[i, r[0]] = r[1]
nt = {}
for kind in ['H', 'S']:
    nt[kind] = Batch(c, H, kind).run(KK, np.ones((S, len(H))), Am, P, Ta=np.full(S, 1.0), tau_p=np.full(S, 0.5), T=10.0)['ntrip']
score = np.abs(nt['H'] - nt['S']) - 0.02 * np.maximum(nt['H'], nt['S'])
i = int(np.argmax(score)); b, s, k, f, Al = rows[i]
print('selected bus', c['labels'][b], 'sign', s, 'kappa', k, 'factor', f, 'ntrip H/S', nt['H'][i], nt['S'][i])
print('share of differing cascades', np.mean(nt['H'] != nt['S']))
save('example', bus=int(c['labels'][b]), sign=s, kappa=k, factor=f)
