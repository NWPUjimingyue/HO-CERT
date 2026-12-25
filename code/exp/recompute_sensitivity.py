"""Recompute the HO-PTDF fields (dF_qs, ddF_qs, chi) of the stored linear results with theory.ho_ptdf_sensitivity.

The sensitivities are pure linear algebra at the dispatch point, so they are refreshed in place without
re-running the time integrations of expA_sweep39, expH_case118 and expR_realgrids.
Usage: python exp/recompute_sensitivity.py
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *

JOBS = [('expA_sweep39', 'case39', ('dF_qs', 'ddF_qs', 'chi')),
        ('expH_case118', 'case118', ('dFqs', 'ddFqs', 'chi')),
        ('expR_gb29', 'gb29', ('dFqs', 'ddFqs', 'chi')),
        ('expR_pegase89', 'pegase89', ('dFqs', 'ddFqs', 'chi'))]

for res, grid, keys in JOBS:
    d = load(res); c = setup(grid); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
    if res == 'expA_sweep39':
        pats = []
        for s in (-1.0, 1.0):
            for b in c['load_buses']:
                p = np.zeros(N); p[b] = s; pats.append(p)
    else:
        pats = []
        for b in d['buses']:
            p = np.zeros(N); p[int(b)] = -1.0; pats.append(p)
    out = [np.zeros_like(d[k]) for k in keys]
    for n, pat in enumerate(pats):
        dP = pat - c['D'] * pat.sum() / c['D'].sum()
        r = ho_ptdf_sensitivity(c, H, w, dP)
        for o, x in zip(out, r):
            o[n] = x
    dmax = np.max(np.abs(out[0] - d[keys[0]]))
    rel = np.max(np.abs(out[1] - d[keys[1]])) / max(np.max(np.abs(d[keys[1]])), 1e-12)
    for k, o in zip(keys, out):
        d[k] = o
    save(res, **d)
    print(f'{res}: max |change dF| {dmax:.2e}, max relative change of the derivative {rel:.2e}')
