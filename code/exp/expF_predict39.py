import os
"""Exp F: predictive power of indices over random scenarios. Feeds Fig 7."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
t0 = time.time()
rng = np.random.default_rng(2026)
c = setup('case39'); cl, _ = pasch_setup(c); N = c['N']
import itertools
configs = list(itertools.product([0, 1], repeat=len(cl)))
Hs = [pasch_hypergraph(cl, cf) for cf in configs]
U = sorted(set(sum(Hs, []))); idx = {h: n for n, h in enumerate(U)}
nS = int(sys.argv[1]) if len(sys.argv) > 1 else 600
rows = []
for s in range(nS):
    b = c['load_buses'][rng.integers(len(c['load_buses']))]; sg = rng.choice([-1.0, 1.0])
    k = 0.0 if rng.random() < 0.2 else float(np.exp(rng.uniform(np.log(1), np.log(40))))
    ci = rng.integers(len(configs)); Ta = float(np.exp(rng.uniform(np.log(0.1), np.log(3.0))))
    tp = float(rng.uniform(0.1, 1.0)); A = float(np.exp(rng.uniform(np.log(0.2), np.log(4.0))))
    rows.append((b, sg, k, ci, Ta, tp, A))
rows = np.array(rows)
feat = {k: np.zeros(nS) for k in ['A_lin', 'peak', 'qs', 'spec', 'cert', 'zeta']}
for s, (b, sg, k, ci, Ta, tp, A) in enumerate(rows):
    b = int(b); ci = int(ci); H = Hs[ci]; w = np.ones(len(H))
    pat = np.zeros(N); pat[b] = sg
    LA = LinearAnalysis(c, H, w, k, 'H', T=Ta + 5.0, dt=1e-3); LA.unit_response(pat, Ta)
    feat['A_lin'][s] = LA.A_lin(tp)
    m = c['margin']
    feat['peak'][s] = A * np.max(np.abs(LA.f1).max(0) / m)
    # quasi-static (with group-coupling stiffness)
    dP = pat - c['D'] * pat.sum() / c['D'].sum()
    dth = np.linalg.pinv(LA.L) @ dP
    dF = c['K'] * np.cos(c['Delta0']) * (c['Inc'] @ dth)
    feat['qs'][s] = np.max(np.abs(c['F0'] + A * dF) / c['C'])
    ev = np.sort(np.linalg.eigvals(LA.L).real)
    feat['spec'][s] = A / ev[1]
    evA = np.linalg.eigvals(LA.A); osc = evA[np.abs(evA.imag) > 1e-6]
    feat['zeta'][s] = np.min(-osc.real / np.abs(osc))
    LA.gamma()
    feat['cert'][s] = float(LA.certified_safe(A, tp, m)) if hasattr(LA, 'certified_safe') else np.nan
    if s % 50 == 0: print(f'lin {s}/{nS} {time.time()-t0:.0f}s', flush=True)
# ground truth
W = np.zeros((nS, len(U)))
for s, ci in enumerate(rows[:, 3].astype(int)):
    for h in Hs[ci]: W[s, idx[h]] = 1.0
pats = np.zeros((nS, N))
for s in range(nS): pats[s, int(rows[s, 0])] = rows[s, 1]
order = np.argsort(rows[:, 4]); out = {}
res = {k: np.zeros(nS) for k in ['ntrip', 'LL', 'first']}
for chunk in np.array_split(order, 6):
    Tmax = 0.5 + rows[chunk, 4].max() + 5.0
    o = Batch(c, U, 'H').run(rows[chunk, 2], W[chunk], rows[chunk, 6], pats[chunk], Ta=rows[chunk, 4], tau_p=rows[chunk, 5], T=Tmax, supervise=True, tau_s=0.1)
    res['ntrip'][chunk] = o['ntrip']; res['LL'][chunk] = o['LL']; res['first'][chunk] = o['first_trip']
print(f'sim done {time.time()-t0:.0f}s', flush=True)
save('expF_predict39', rows=rows, **{'f_' + k: v for k, v in feat.items()}, **res)
print('saved')
