import os
"""Recompute certified bounds of Exp A with the 1% quadrature margin on Gamma (theory.py current version)."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
d = load('expA_sweep39'); c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
k = d['kappas']; cases = d['cases']
A_lo = np.zeros((len(cases), len(k))); A_up = np.zeros_like(A_lo)
t0 = time.time()
for ci, (b, s) in enumerate(cases):
    pat = np.zeros(N); pat[int(b)] = s
    for ki, kk in enumerate(k):
        LA = LinearAnalysis(c, H, w, kk, 'H', T=6.0, dt=1e-3); LA.unit_response(pat, 1.0); LA.gamma()
        A_lo[ci, ki], A_up[ci, ki] = LA.bounds(0.5)
    print(ci, f'{time.time()-t0:.0f}s', flush=True)
d['A_lo'] = A_lo; d['A_up'] = A_up
save('expA_sweep39', **d)
print('saved')
