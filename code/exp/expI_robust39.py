import os
"""Exp I: robustness (noise, inertia heterogeneity, loading, waveform, reset, surrogate miscalibration). Feeds Fig 10."""
import sys, time; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
t0 = time.time()
c0 = setup('case39'); cl, H = pasch_setup(c0); w = np.ones(len(H)); N = c0['N']
lab = list(c0['labels'])
bsel = [lab.index(b) for b in [3, 4, 8, 16, 21, 27]]
kap = [0.0, 10.0]
out = {}
PARTS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['noise', 'inertia', 'loading', 'wave', 'reset', 'rayleigh']

def thresholds(c, kind='H', waveform='rect', Ta=1.0, tau_r=0.5, noise=None, seed=0, theta_cal=None, buses=bsel, kappas=kap, iters=11):
    S = len(buses) * len(kappas)
    KK = np.tile(kappas, len(buses)); BB = np.repeat(buses, len(kappas))
    pats = np.zeros((S, N)); pats[np.arange(S), BB] = -1.0
    Al = np.array([a_lin(c, H, w, k, 'H', pats[s], Ta, 0.5, T=Ta + 5.5 if waveform != 'sine' else 10.5, tau_r=tau_r)['A_lin'] if waveform == 'rect' else
                   _alin_wave(c, k, pats[s], Ta, waveform, tau_r) for s, k in enumerate(KK)])
    rng = int(seed)
    kw = dict(waveform=waveform, tau_r=tau_r)
    if noise is not None: kw.update(noise=noise, rng=rng)
    As = acrit_sim(c, H, kind, KK, np.ones((S, len(H))), pats, np.full(S, Ta), np.full(S, 0.5), 0.8 * Al, 1.25 * Al,
                   iters=iters, T=(Ta + 6.0) if waveform != 'sine' else 11.0, theta_cal=theta_cal, **kw) if theta_cal is None else \
        acrit_sim_cal(c, H, KK, pats, Ta, Al, theta_cal, iters)
    return Al.reshape(len(buses), len(kappas)), As.reshape(len(buses), len(kappas))

def _alin_wave(c, k, pat, Ta, waveform, tau_r):
    LA = LinearAnalysis(c, H, w, k, 'H', T=(2 * Ta + 5.0) if waveform == 'ramp' else 10.0, dt=1e-3)
    LA.unit_response(pat, Ta, waveform=waveform); return LA.A_lin(0.5, tau_r=tau_r)

def acrit_sim_cal(c, H, KK, pats, Ta, Al, theta_cal, iters):
    S = len(KK); lo = 0.8 * Al; hi = 1.25 * Al
    sim = Batch(c, H, 'S', theta_cal=theta_cal)
    def trips(A):
        return sim.run(KK, np.ones((S, len(H))), A, pats, Ta=np.full(S, Ta), tau_p=np.full(S, 0.5), T=Ta + 6.0)['ntrip'] > 0
    for _ in range(3):
        th = trips(hi); hi = np.where(th, hi, hi * 1.8)
    for _ in range(3):
        tl = trips(lo); lo = np.where(tl, lo * 0.6, lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi); tm = trips(mid); hi = np.where(tm, mid, hi); lo = np.where(tm, lo, mid)
    return 0.5 * (lo + hi)

# (a) noise
if 'noise' in PARTS:
    import scipy.linalg as sl
    from theory import stiffness, state_matrix
    Lk, _ = stiffness(c0, H, w, 0.0, 'H'); Jk = state_matrix(c0, Lk)
    G = np.vstack([np.zeros((N, N)), np.diag(1 / c0['M'])])
    Pc = sl.solve_continuous_lyapunov(Jk - 1e-6 * np.eye(2 * N), -G @ G.T)[:N, :N]
    fstd = c0['K'] * np.cos(c0['Inc'] @ c0['theta0']) * np.sqrt(np.einsum('li,ij,lj->l', c0['Inc'], Pc, c0['Inc']))
    prot = np.isfinite(c0['C']) & (c0['C'] < 1e6)
    r_unit = np.max((fstd / (c0['C'] - np.abs(c0['F0'])))[prot])
    out['noise_r_unit'] = r_unit
    print('unit-noise flow std / margin (max over lines):', r_unit, flush=True)
    for sig in [0.0, 0.05, 0.1, 0.2]:          # sig = target max_l std(F_l)/m_l
        for seed in range(3 if sig > 0 else 1):
            Al, As = thresholds(c0, noise=sig / r_unit if sig > 0 else None, seed=seed)
            out[f'noise_{sig}_{seed}_Alin'] = Al; out[f'noise_{sig}_{seed}_Asim'] = As
        print(f'noise {sig} {time.time()-t0:.0f}s', flush=True)
# (b) inertia heterogeneity
if 'inertia' in PARTS:
    for sp in [0.0, 0.3, 0.6]:
        for seed in range(3 if sp > 0 else 1):
            c = setup('case39', H_spread=sp, seed=seed + 10)
            Al, As = thresholds(c)
            out[f'inert_{sp}_{seed}_Alin'] = Al; out[f'inert_{sp}_{seed}_Asim'] = As
        print(f'inertia {sp} {time.time()-t0:.0f}s', flush=True)
# (c) loading: H, S, Pi thresholds at kappa=10 for all load buses
if 'loading' in PARTS:
    for ls in [0.9, 1.0, 1.1, 1.2, 1.3]:
        c = setup('case39', load_scale=ls)
        for kind in ['H', 'S', 'Pi']:
            Al, As = thresholds(c, kind=kind, buses=c['load_buses'], kappas=[10.0])
            out[f'load_{ls}_{kind}_Asim'] = As; out[f'load_{ls}_{kind}_Alin'] = Al
        # miscalibrated S: weights from nominal loading operating point
        cn = setup('case39', load_scale=1.0)
        Al, As = thresholds(c, kind='S', buses=c['load_buses'], kappas=[10.0], theta_cal=cn['theta0'])
        out[f'load_{ls}_Smis_Asim'] = As
        print(f'loading {ls} {time.time()-t0:.0f}s', flush=True)
# (d) waveforms
if 'wave' in PARTS:
    for wf, Ta in [('rect', 1.0), ('ramp', 1.0), ('sine', 0.8), ('sine', 1.6)]:
        Al, As = thresholds(c0, waveform=wf, Ta=Ta)
        out[f'wave_{wf}_{Ta}_Alin'] = Al; out[f'wave_{wf}_{Ta}_Asim'] = As
        print(f'wave {wf} {Ta} {time.time()-t0:.0f}s', flush=True)
# (e) reset time constant
if 'reset' in PARTS:
    for tr in [0.05, 0.5, 5.0]:
        Al, As = thresholds(c0, tau_r=tr)
        out[f'reset_{tr}_Alin'] = Al; out[f'reset_{tr}_Asim'] = As
        print(f'reset {tr} {time.time()-t0:.0f}s', flush=True)
# (f) Rayleigh coefficient sensitivity
if 'rayleigh' in PARTS:
    for cd in [0.0025, 0.005, 0.01]:
        c = setup('case39'); c['c_d'] = cd
        Al, As = thresholds(c)
        out[f'rayleigh_{cd}_Alin'] = Al; out[f'rayleigh_{cd}_Asim'] = As
        print(f'rayleigh {cd} {time.time()-t0:.0f}s', flush=True)
save('expI_robust39_' + '_'.join(PARTS), bsel=np.array(bsel), **out)
print('saved')
