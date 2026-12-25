import os
"""Exp K2: check of the budget (harmonic-mean) bound of Proposition 6 for instantaneous protection (tau_p = 0)."""
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
d = load('expK_multibus39'); meta = d['meta']
c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']
rng = np.random.default_rng(5); sel = rng.choice(len(meta), 60, replace=False)
out = {'sel': sel}
for k in [0.0, 40.0]:
    single = {}
    pair = []; hm = []; mn = []
    for i in sel:
        a, b, sa, sb, _ = meta[i]
        for bus, sg in [(a, sa), (b, sb)]:
            if (bus, sg) not in single:
                e = np.zeros(N); e[bus] = sg; single[(bus, sg)] = a_lin(c, H, w, k, 'H', e, 1.0, 0.0, T=6.5)['A_lin']
        e = np.zeros(N); e[a] = 0.5 * sa; e[b] = 0.5 * sb
        pair.append(a_lin(c, H, w, k, 'H', e, 1.0, 0.0, T=6.5)['A_lin'])
        A1, A2 = single[(a, sa)], single[(b, sb)]; hm.append(2 / (1 / A1 + 1 / A2)); mn.append(min(A1, A2))
    out[f'pair_{k}'] = np.array(pair); out[f'hm_{k}'] = np.array(hm); out[f'min_{k}'] = np.array(mn)
    r = np.array(pair) / np.array(hm); print(k, 'pair/harmonic min', r.min(), 'median', np.median(r), 'pair/min-single min', (np.array(pair) / np.array(mn)).min(), flush=True)
save('expK2_tp0', **out)
