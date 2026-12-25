import os
"""Exp D: projection-preserving Pasch trades (identical weighted 2-section). Feeds Fig 5."""
import sys, time, itertools; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
t0 = time.time()
out_all = {}
for load_scale in [1.0, 1.15]:
    c = setup('case39', load_scale=load_scale); cl, _ = pasch_setup(c); N = c['N']
    configs = list(itertools.product([0, 1], repeat=len(cl)))
    buses = c['load_buses']; kappa = 10.0; Ta, tau_p, T = 1.0, 0.5, 8.0
    # all configs share the candidate union of hyperedges -> use union H with masks
    Hs = [pasch_hypergraph(cl, cf) for cf in configs]
    U = sorted(set(sum(Hs, [])))
    idx = {h: n for n, h in enumerate(U)}
    masks = np.zeros((len(configs), len(U)))
    for n, Hc in enumerate(Hs):
        for h in Hc: masks[n, idx[h]] = 1.0
    # sanity: identical weighted 2-sections
    from itertools import combinations
    def sec(Hc):
        d = {}
        for t in Hc:
            for p in combinations(t, 2): d[p] = d.get(p, 0) + 1
        return d
    assert all(sec(Hc) == sec(Hs[0]) for Hc in Hs)
    # linear thresholds per (config,bus)
    S = len(configs) * len(buses)
    A_lin = np.zeros(S); A_lin_Pi = np.zeros(S); pats = np.zeros((S, N)); W = np.zeros((S, len(U)))
    n = 0
    for ci, cf in enumerate(configs):
        for b in buses:
            pat = np.zeros(N); pat[b] = -1.0
            A_lin[n] = a_lin(c, Hs[ci], np.ones(len(Hs[ci])), kappa, 'H', pat, Ta, tau_p, T=6.0)['A_lin']
            if ci == 0:
                A_lin_Pi[n] = a_lin(c, Hs[ci], np.ones(len(Hs[ci])), kappa, 'Pi', pat, Ta, tau_p, T=6.0)['A_lin']
            pats[n] = pat; W[n] = masks[ci]; n += 1
    print(f'lin done {time.time()-t0:.0f}s', flush=True)
    KK = np.full(S, kappa)
    A_sim = acrit_sim(c, U, 'H', KK, W, pats, np.full(S, Ta), np.full(S, tau_p), 0.7 * A_lin, 1.4 * A_lin, iters=9, T=6.5)
    print(f'sim done {time.time()-t0:.0f}s', flush=True)
    # cascades at common amplitude per bus: 1.5 x median threshold over configs
    Ab = np.median(A_sim.reshape(len(configs), len(buses)), axis=0)
    Acom = np.tile(1.5 * Ab, len(configs))
    res = {}
    for sup, ts in [(False, 0.0), (True, 0.1)]:
        sim = Batch(c, U, 'H')
        o = sim.run(KK, W, Acom, pats, Ta=np.full(S, Ta), tau_p=np.full(S, tau_p), T=T, supervise=sup, tau_s=ts)
        res[sup] = o
    # same for S surrogate (Jacobian-matched) and Pi (projection) at common amplitude
    resS = Batch(c, U, 'S').run(KK, W, Acom, pats, Ta=np.full(S, Ta), tau_p=np.full(S, tau_p), T=T, supervise=False)
    resPi = Batch(c, U, 'Pi').run(KK, W, Acom, pats, Ta=np.full(S, Ta), tau_p=np.full(S, tau_p), T=T, supervise=False)
    key = f'L{load_scale}'
    out_all[key + '_A_lin'] = A_lin.reshape(len(configs), len(buses))
    out_all[key + '_A_lin_Pi'] = A_lin_Pi.reshape(len(configs), len(buses))[0]
    out_all[key + '_A_sim'] = A_sim.reshape(len(configs), len(buses))
    out_all[key + '_Acom'] = Acom.reshape(len(configs), len(buses))
    for sup in [False, True]:
        o = res[sup]; tag = key + ('_sup' if sup else '_uns')
        out_all[tag + '_ntrip'] = o['ntrip'].reshape(len(configs), len(buses))
        out_all[tag + '_LL'] = o['LL'].reshape(len(configs), len(buses))
        out_all[tag + '_first'] = o['first_trip'].reshape(len(configs), len(buses))
        out_all[tag + '_trip_t'] = o['trip_t'].reshape(len(configs), len(buses), -1)
    for nm, o in [('S', resS), ('Pi', resPi)]:
        out_all[key + f'_{nm}_ntrip'] = o['ntrip'].reshape(len(configs), len(buses))
        out_all[key + f'_{nm}_LL'] = o['LL'].reshape(len(configs), len(buses))
        out_all[key + f'_{nm}_trip_t'] = o['trip_t'].reshape(len(configs), len(buses), -1)
    print(f'{key} done {time.time()-t0:.0f}s', flush=True)
save('expD_pasch39', configs=np.array(configs), buses=np.array(buses), **out_all)
print('saved')
