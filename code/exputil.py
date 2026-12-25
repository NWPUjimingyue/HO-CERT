import os
"""Shared experiment set-up for all figures."""
import numpy as np
from hogrid import *
from theory import *

RES = os.environ.get('HOCERT_RESULTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'))
import os
os.makedirs(RES, exist_ok=True)

DEFAULTS = dict(alpha=0.15, floor=0.5, Ta=1.0, tau_p=0.5, tau_r=0.5, t0=0.5, T=8.0, dt=1e-3)


ALPHA = 0.15   # relay tolerance (pick-up = (1 + ALPHA) x max(|F*|, floor))


def setup(name='case39', load_scale=1.0, alpha=None, floor=0.5, H_spread=0.0, seed=0):
    alpha = ALPHA if alpha is None else alpha
    c = load_case(name, load_scale)
    rng = np.random.default_rng(seed) if H_spread > 0 else None
    c = dynamic_params(c, rng=rng, H_spread=H_spread)
    if os.environ.get('PAPER_CD') is not None:
        c['c_d'] = float(os.environ['PAPER_CD'])
    c = operating_point(c)
    c = set_capacity(c, alpha=alpha, floor=floor)
    N = c['N']; deg = np.bincount(np.r_[c['src'], c['dst']], minlength=N)
    radial = np.array([(deg[a] == 1 or deg[b] == 1) for a, b in zip(c['src'], c['dst'])])
    c['radial'] = radial
    c['C'] = np.where(radial, 1e9, c['C'])
    c['margin'] = c['C'] - np.abs(c['F0'])
    c['load_buses'] = [i for i in range(N) if c['Pd'][i] > 0 and not c['isgen'][i]]
    return c


def pasch_setup(c, states=None, hop=4):
    cl = control_clusters(c, hop=hop)
    if states is None:
        states = [0] * len(cl)
    return cl, pasch_hypergraph(cl, states)


def acrit_sim(c, H, kind, kappas, wmasks, patterns, Tas, taus, lo, hi, iters=9, T=8.0, t0=0.5,
              supervise=False, dt=1e-3, chunk=400, theta_cal=None, **kw):
    """Vectorised bisection on the attack amplitude for the first secondary trip.
    lo/hi: per-scenario brackets (hi assumed to trip; checked)."""
    S = len(kappas)
    lo = np.array(lo, float).copy(); hi = np.array(hi, float).copy()
    sim = Batch(c, H if kind != 'P' else [], kind=kind, dt=dt, theta_cal=theta_cal)

    def trips(A):
        res = np.zeros(S, bool)
        for s0 in range(0, S, chunk):
            sl = slice(s0, min(S, s0 + chunk))
            wm = wmasks[sl] if kind != 'P' else np.zeros((sl.stop - sl.start, 0))
            out = sim.run(np.asarray(kappas)[sl] if kind != 'P' else np.zeros(sl.stop - sl.start), wm, A[sl],
                          patterns[sl], Ta=np.asarray(Tas)[sl], tau_p=np.asarray(taus)[sl], T=T, t0=t0,
                          supervise=supervise, **kw)
            res[sl] = out['ntrip'] > 0
        return res

    # make sure hi trips (expand up to 3 times)
    for _ in range(3):
        th = trips(hi)
        if th.all(): break
        hi = np.where(th, hi, hi * 1.8)
    th = trips(hi); hi = np.where(th, hi, np.inf)
    # make sure lo does not trip (shrink up to 3 times)
    for _ in range(3):
        tl = trips(lo)
        if not tl.any(): break
        lo = np.where(tl, lo * 0.6, lo)
    fin = np.isfinite(hi)
    for _ in range(iters):
        mid = np.where(fin, 0.5 * (lo + hi), lo)
        tm = trips(np.where(fin, mid, 0.0))
        hi = np.where(fin & tm, mid, hi)
        lo = np.where(fin & ~tm, mid, lo)
    return np.where(fin, 0.5 * (lo + hi), np.inf)


def a_lin(c, H, w, kappa, kind, pattern, Ta, tau_p, T=8.0, dt=1e-3, tau_r=0.5, certified=False, t0=0.0):
    LA = LinearAnalysis(c, H, w, kappa, kind, T=T, dt=dt)
    LA.unit_response(pattern, Ta, t0=t0)
    out = {'A_lin': LA.A_lin(tau_p, c['margin'], tau_r)}
    if certified:
        LA.gamma()
        out['A_lo'], out['A_up'] = LA.bounds(tau_p, c['margin'], tau_r)
    out['LA'] = LA
    return out


def save(name, **arrs):
    np.savez_compressed(f'{RES}/{name}.npz', **arrs)


def load(name):
    return dict(np.load(f'{RES}/{name}.npz', allow_pickle=True))
