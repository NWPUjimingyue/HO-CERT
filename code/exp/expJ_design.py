import os
"""Exp J: certified worst-case design of the coordination gain. Feeds Fig 11."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
name = sys.argv[1]
t0 = time.time()
c = setup(name); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
ks = np.array([0, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 40, 60, 80])
buses = list(c['load_buses'])
signs = [-1.0, 1.0] if name == 'case39' else [-1.0]
cases = [(b, s) for b in buses for s in signs]
Alin = np.full((len(cases), len(ks)), np.nan); Alo = np.full_like(Alin, np.nan); Aup = np.full_like(Alin, np.nan)
cert = name == 'case39'
for i, (b, s) in enumerate(cases):
    pat = np.zeros(N); pat[b] = s
    for j, k in enumerate(ks):
        r = a_lin(c, H, w, k, 'H', pat, 1.0, 0.5, T=6.5, certified=cert)
        Alin[i, j] = r['A_lin']
        if cert: Alo[i, j], Aup[i, j] = r['A_lo'], r['A_up']
    print(i, len(cases), f'{time.time()-t0:.0f}s', flush=True)
save(f'expJ_design_{name}', ks=ks, cases=np.array(cases), Alin=Alin, Alo=Alo, Aup=Aup, labels=np.array(c['labels']))
print('saved')
