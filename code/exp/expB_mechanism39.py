import os
"""Exp B: (1) time series of P/Pi/S/H; (2) epsilon-scaling of model discrepancies; (3) divergence vs first trip. Feeds Fig 3."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
t0 = time.time()
c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']; lab = list(c['labels'])
out = {}
# (1) time series
ex = load('example')
b = lab.index(int(ex['bus'])); kap = float(ex['kappa']); fac = float(ex['factor']); sgn = float(ex['sign'])
pat = np.zeros(N); pat[b] = sgn
Al = a_lin(c, H, w, kap, 'H', pat, 1.0, 0.5, T=6.0)['A_lin']; A = fac * Al
for kind, k, sup in [('P', 0.0, False), ('Pi', kap, False), ('S', kap, False), ('H', kap, False), ('H', kap, True)]:
    o = Batch(c, H if kind != 'P' else [], kind).run(np.array([k]), np.ones((1, len(H))) if kind != 'P' else np.zeros((1, 0)),
             np.array([A]), pat[None], Ta=np.array([1.0]), tau_p=np.array([0.5]), T=10.0, record=['theta', 'omega', 'F', 's'],
             supervise=sup, tau_s=0.1)
    tag = f'ts_{kind}_{int(sup)}'
    for key in ['theta', 'omega', 'F', 's']:
        out[tag + '_' + key] = o[key][:, 0, :].astype(np.float32)
    out[tag + '_trip_t'] = o['trip_t'][0]; out['ts_t'] = o['rec_t']
out['ts_bus'] = b; out['ts_sign'] = sgn; out['ts_A'] = A; out['ts_kappa'] = kap; out['ts_Alin'] = Al
print(f'ts done {time.time()-t0:.0f}s', flush=True)
# (2) epsilon scaling (no protection)
bs = lab.index(16); pat2 = np.zeros(N); pat2[bs] = -1.0
eps = np.geomspace(1e-3, 1.0, 13)
for ls in [1.0, 0.2]:
    cc = setup('case39', load_scale=ls)
    traj = {}
    for kind, k in [('P', 0.0), ('Pi', 10.0), ('S', 10.0), ('H', 10.0)]:
        B = len(eps)
        o = Batch(cc, H if kind != 'P' else [], kind).run(np.full(B, k), np.ones((B, len(H))) if kind != 'P' else np.zeros((B, 0)), eps,
                 np.repeat(pat2[None], B, 0), Ta=np.full(B, 1.0), tau_p=np.full(B, 1e9), T=6.0, record=['theta'],
                 C_override=np.full((B, len(cc['K'])), 1e9))
        th = o['theta']; traj[kind] = th[:, :, cc['src']] - th[:, :, cc['dst']]   # (t, B, L)
    for kind in ['P', 'Pi', 'S']:
        out[f'eps_{ls}_H_{kind}'] = np.max(np.abs(traj['H'] - traj[kind]), axis=(0, 2))
    out[f'eps_{ls}_Hdev'] = np.max(np.abs(traj['H'] - (cc['Inc'] @ cc['theta0'])[None, None, :]), axis=(0, 2))
out['eps'] = eps
print(f'eps done {time.time()-t0:.0f}s', flush=True)
# (3) divergence time vs first trip across buses (unsupervised), kappa=10, A = 1.5 and 2.0 x A_lin
rows = []
for fac2 in [1.5, 2.0]:
    pats = []; As = []
    for bb in c['load_buses']:
        p = np.zeros(N); p[bb] = -1.0
        As.append(fac2 * a_lin(c, H, w, 10.0, 'H', p, 1.0, 0.5, T=6.0)['A_lin']); pats.append(p)
    pats = np.array(pats); As = np.array(As); B = len(As)
    oH = Batch(c, H, 'H').run(np.full(B, 10.0), np.ones((B, len(H))), As, pats, Ta=np.full(B, 1.0), tau_p=np.full(B, 0.5), T=10.0, record=['theta'])
    oS = Batch(c, H, 'S').run(np.full(B, 10.0), np.ones((B, len(H))), As, pats, Ta=np.full(B, 1.0), tau_p=np.full(B, 0.5), T=10.0, record=['theta'])
    dH = oH['theta'][:, :, c['src']] - oH['theta'][:, :, c['dst']]; dS = oS['theta'][:, :, c['src']] - oS['theta'][:, :, c['dst']]
    diff = np.max(np.abs(dH - dS), axis=2)       # (t, B)
    tt = oH['rec_t']
    for j in range(B):
        idx = np.where(diff[:, j] > 1e-2)[0]
        tdiv = tt[idx[0]] if len(idx) else np.inf
        rows.append((fac2, c['load_buses'][j], oH['first_trip'][j], oS['first_trip'][j], tdiv, oH['ntrip'][j], oS['ntrip'][j], oH['LL'][j], oS['LL'][j], diff[:, j].max()))
out['div_rows'] = np.array(rows)
print(f'div done {time.time()-t0:.0f}s', flush=True)
save('expB_mechanism39', **out)
print('saved')
