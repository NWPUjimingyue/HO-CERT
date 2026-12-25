import os
"""Exp D2: Pasch trades under strong stress (kappa=20, A=2.5 A_lin(kappa=20)), both attack signs."""
import sys, time, itertools; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
t0 = time.time()
c = setup('case39'); cl, _ = pasch_setup(c); N = c['N']
configs = list(itertools.product([0, 1], repeat=len(cl)))
Hs = [pasch_hypergraph(cl, cf) for cf in configs]
U = sorted(set(sum(Hs, []))); idx = {h: n for n, h in enumerate(U)}
masks = np.zeros((len(configs), len(U)))
for n, Hc in enumerate(Hs):
    for h in Hc: masks[n, idx[h]] = 1.0
A = load('expA_sweep39'); k = list(A['kappas']); j20 = k.index(20.0)
cases = [(int(b), s) for b, s in A['cases']]
out = {}
for fac in [2.5]:
    S = len(configs) * len(cases)
    pats = np.zeros((S, N)); W = np.zeros((S, len(U))); Am = np.zeros(S); n = 0
    for ci in range(len(configs)):
        for cj, (b, s) in enumerate(cases):
            pats[n, b] = s; W[n] = masks[ci]; Am[n] = fac * A['A_lin_H'][cj, j20]; n += 1
    KK = np.full(S, 20.0)
    for kind, sup in [('H', False), ('H', True), ('S', False), ('Pi', False)]:
        res = {'ntrip': np.zeros(S), 'LL': np.zeros(S), 'first': np.zeros(S), 'trip_t': np.zeros((S, len(c['K'])))}
        for ch in np.array_split(np.arange(S), 4):
            o = Batch(c, U, kind).run(KK[ch], W[ch], Am[ch], pats[ch], Ta=np.full(len(ch), 1.0), tau_p=np.full(len(ch), 0.5), T=10.0, supervise=sup, tau_s=0.1)
            res['ntrip'][ch] = o['ntrip']; res['LL'][ch] = o['LL']; res['first'][ch] = o['first_trip']; res['trip_t'][ch] = o['trip_t']
        tag = f'f{fac}_{kind}_{int(sup)}'
        for kk_, v in res.items(): out[f'{tag}_{kk_}'] = v.reshape(len(configs), len(cases), *v.shape[1:])
        print(tag, f'{time.time()-t0:.0f}s', flush=True)
save('expD2_pasch_strong', configs=np.array(configs), cases=np.array(cases), **out)
print('saved')
