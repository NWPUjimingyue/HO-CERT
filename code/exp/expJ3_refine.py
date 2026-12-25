import os
"""Exp J3: refine the certified worst-case optimum of the gain (IEEE 39) around the coarse optimum."""
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
d = load('expJ_design_case39'); ks = d['ks']; cases = d['cases']; Alo = d['Alo']
c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
wc = np.nanmin(Alo, 0); j = int(np.nanargmax(wc)); j0, j1 = max(j - 1, 0), min(j + 1, len(ks) - 1)
cand = sorted(set(int(np.nanargmin(Alo[:, jj])) for jj in range(j0, j1 + 1)) |
              set(int(i) for i in np.argsort(Alo[:, j])[:3]))
kf = np.linspace(ks[j0], ks[j1], 26)
R = np.zeros((len(cand), len(kf)))
for a, i in enumerate(cand):
    pat = np.zeros(N); pat[int(cases[i][0])] = cases[i][1]
    R[a] = [a_lin(c, H, w, k, 'H', pat, 1.0, 0.5, T=6.5, certified=True)['A_lo'] for k in kf]
wf = R.min(0); jf = int(np.argmax(wf))
save('expJ3_refine', kf=kf, cand=np.array(cand), Alo_ref=R)
print('kappa* =', kf[jf], 'worst A_lo =', wf[jf], 'candidates', [tuple(cases[i]) for i in cand])
