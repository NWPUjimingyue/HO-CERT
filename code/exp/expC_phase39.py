import os
"""Exp C: A x kappa landscapes for hypergraphs with different pair-overlap eta. Feeds Fig 4."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
t0 = time.time()
c = setup('case39'); N = c['N']
deg = np.bincount(np.r_[c['src'], c['dst']], minlength=N)
cand = [t for t in local_triads(c, radius=2) if not any(c['isgen'][i] and deg[i] == 1 for i in t)]
rng = np.random.default_rng(7)
targets = [0.0, 0.5, 0.95]; nsamp = 2; m = 16
kappas = np.array([0, 2.5, 5, 10, 20, 40.0])
As = np.linspace(0.2, 3.0, 13)
buses = c['load_buses'][::2]
out = {}
for ti, et in enumerate(targets):
    for si in range(nsamp):
        H = sample_hypergraph(cand, m, et, rng)
        w = np.ones(len(H)); eta = overlap_eta(H)
        KK, AA, BB = np.meshgrid(kappas, As, np.arange(len(buses)), indexing='ij')
        KK, AA, BB = KK.ravel(), AA.ravel(), BB.ravel(); S = len(KK)
        pats = np.zeros((S, N)); pats[np.arange(S), np.array(buses)[BB]] = -1.0
        Wm = np.ones((S, len(H)))
        res = {}
        for kind in ['H', 'S']:
            o = {'ntrip': np.zeros(S), 'LL': np.zeros(S)}
            for ch in np.array_split(np.arange(S), 8):
                r = Batch(c, H, kind).run(KK[ch], Wm[ch], AA[ch], pats[ch], Ta=np.full(len(ch), 1.0), tau_p=np.full(len(ch), 0.5), T=7.0, supervise=True, tau_s=0.1)
                o['ntrip'][ch] = r['ntrip']; o['LL'][ch] = r['LL']
            res[kind] = o
        Alin = np.zeros((len(kappas), len(buses))); Alo = np.zeros_like(Alin)
        for ki, k in enumerate(kappas):
            for bi, b in enumerate(buses):
                pat = np.zeros(N); pat[b] = -1.0
                r = a_lin(c, H, w, k, 'H', pat, 1.0, 0.5, T=6.0, certified=True)
                Alin[ki, bi] = r['A_lin']; Alo[ki, bi] = r['A_lo']
        tag = f'e{ti}_s{si}'
        out[tag + '_H'] = np.array(H); out[tag + '_eta'] = eta
        for kind in ['H', 'S']:
            out[tag + f'_{kind}_ntrip'] = res[kind]['ntrip'].reshape(len(kappas), len(As), len(buses))
            out[tag + f'_{kind}_LL'] = res[kind]['LL'].reshape(len(kappas), len(As), len(buses))
        out[tag + '_Alin'] = Alin; out[tag + '_Alo'] = Alo
        print(f'eta target {et} sample {si}: realised eta={eta:.2f}  {time.time()-t0:.0f}s', flush=True)
save('expC_phase39', kappas=kappas, As=As, buses=np.array(buses), targets=np.array(targets), **out)
print('saved')
