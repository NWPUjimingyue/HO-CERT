"""Additional experiments of the TCAS-I version.

Usage: python expT_review.py PART [ARGS]
  bounds GRID   certified bounds, gamma(A_lin), feasible range and run time for every load bus (case39, case118, gb29, pegase89)
  step          sensitivity of the bounds to the time step (IEEE 39)
  wave          worst-case waveform |g| <= 1: certificate for every waveform and onset of switching attacks (IEEE 39)
  index         delay-aware sustained-overload index for the 600 scenarios of expF_predict39
  mono          monotonicity of the trip event in the amplitude (IEEE 39)
  sim118        simulated onsets for the remaining load buses of IEEE 118
  struct        settled flows of H and Pi against the gain (non-reciprocal layer), all grids
  scalar        scalar small-gain certificate and static onset criteria against the vector certificate, all grids (needs the bounds files)
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
import fast
t0 = time.time(); PART = sys.argv[1]; tau_p, Ta = 0.5, 1.0
DT = {'case39': 1e-3, 'case118': 2e-3, 'gb29': 2.5e-4, 'pegase89': 5e-4}


def gridbuses(name, c):
    return [i for i in range(c['N']) if c['Pd'][i] > 0] if name in ('gb29', 'pegase89') else list(c['load_buses'])


if PART == 'bounds':
    name = sys.argv[2]; c = setup(name); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']; dt = DT[name]
    bs = gridbuses(name, c); cases = [(b, s) for b in bs for s in ((-1, 1) if name == 'case39' else (-1,))]
    ks = [0, 1, 2.5, 5, 10, 20, 40.] if name == 'case39' else [0, 10.]
    R = {q: np.full((len(cases), len(ks)), np.nan) for q in ('A_lin', 'A_lo', 'A_up', 'gamma', 'feas')}
    tG = []; tB = []
    for j, k in enumerate(ks):
        s = time.time(); LA = LinearAnalysis(c, H, w, k, 'H', T=8.0 if name == 'case39' else 6.0, dt=dt); LA.gamma(); tG.append(time.time() - s)
        for i, (b, sg) in enumerate(cases):
            s = time.time(); p = np.zeros(N); p[b] = sg; LA.unit_response(p, Ta); f = np.ascontiguousarray(LA.f1)
            Al = fast.a_lin(f, c, tau_p, dt); R['A_lin'][i, j] = Al
            R['A_lo'][i, j], R['A_up'][i, j], R['gamma'][i, j], R['feas'][i, j] = fast.bounds(LA, c, tau_p, Al); tB.append(time.time() - s)
        print(name, k, f'{time.time() - t0:.0f}s', 'Gamma', round(tG[-1], 1), flush=True)
    save(f'expT_bounds_{name}', cases=np.array(cases), kappas=np.array(ks), t_gamma=np.array(tG), t_case=np.array(tB), **R)
    print(name, 'gamma med/max', np.nanmedian(R['gamma']), np.nanmax(R['gamma']), 'nan', np.isnan(R['gamma']).sum(), 'feas min/med', np.nanmin(R['feas']), np.nanmedian(R['feas']),
          'lo/lin med/min', np.median(R['A_lo'] / R['A_lin']), np.min(R['A_lo'] / R['A_lin']), 'up finite', np.isfinite(R['A_up']).sum(), R['A_up'].size, 'case s', np.median(tB))
if PART == 'step':
    c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); out = {}
    for dt in (1e-3, 5e-4):
        r = []
        for k in (0, 10, 40.):
            LA = LinearAnalysis(c, H, w, k, 'H', T=8.0, dt=dt); LA.gamma()
            for b in c['load_buses']:
                p = np.zeros(c['N']); p[b] = -1; LA.unit_response(p, Ta); f = np.ascontiguousarray(LA.f1); Al = fast.a_lin(f, c, tau_p, dt)
                r.append([Al, *fast.bounds(LA, c, tau_p, Al)[:2]])
        out[str(dt)] = np.array(r)
    a, b = out['0.001'], out['0.0005']; print('max rel change A_lin, A_lo, A_up (%)', 100 * np.nanmax(np.abs(a / b - 1), axis=0)); save('expT_step39', dt1=a, dt05=b)
if PART == 'wave':
    c = setup('case39'); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']; bs = list(c['load_buses']); ks = [0, 2.5, 10, 40.]; dt = 1e-3
    P = np.geomspace(0.2, 6.0, 36); nl = len(c['K']); ok = ~c['radial']; cd = c['K'] * np.cos(c['Delta0'])
    wc1 = np.zeros((len(bs), len(ks))); wc = wc1.copy(); sq = np.zeros((len(bs), len(ks), len(P))); rect = wc1.copy(); conv = []
    for j, k in enumerate(ks):
        L1 = LinearAnalysis(c, H, w, k, 'H', T=30.0, dt=dt); G30 = L1.gamma(); L2 = LinearAnalysis(c, H, w, k, 'H', T=60.0, dt=2e-3); G60 = L2.gamma()
        conv.append(np.max(G60[:nl][ok] / G30[:nl][ok]) - 1)
        LA = LinearAnalysis(c, H, w, k, 'H', T=14.0, dt=2e-3)
        for i, b in enumerate(bs):
            p = np.zeros(N); p[b] = -1.0; y = G60[:, b]; L2.y1 = y[None, :]; L2.f1 = (y[:nl] * cd)[None, :]
            wc1[i, j] = np.min(c['margin'][ok] / (cd * y[:nl])[ok])
            lo, hi = 0.0, wc1[i, j]
            for _ in range(22):
                m = 0.5 * (lo + hi); e = L2.eta(m)
                if e is not None and np.all((m * cd * y[:nl] + e)[ok] < c['margin'][ok]): lo = m
                else: hi = m
            wc[i, j] = lo
            for q, per in enumerate(P):
                LA.unit_response(p, per, waveform='square'); sq[i, j, q] = fast.a_lin(np.ascontiguousarray(LA.f1), c, tau_p, LA.dt)
            LA.unit_response(p, Ta); rect[i, j] = fast.a_lin(np.ascontiguousarray(LA.f1), c, tau_p, LA.dt)
        print('wave', k, f'{time.time() - t0:.0f}s', 'conv', conv[-1], flush=True)
    S = len(bs) * len(ks); qi = sq.argmin(2); Al = sq.min(2).ravel(); pats = np.zeros((S, N)); pats[np.arange(S), np.repeat(bs, len(ks))] = -1.0
    sim = acrit_sim(c, H, 'H', np.tile(ks, len(bs)), np.ones((S, len(H))), pats, P[qi].ravel(), np.full(S, tau_p), 0.6 * Al, 1.3 * Al, iters=9, T=14.0, waveform='square').reshape(len(bs), len(ks))
    sim0 = acrit_sim(c, H, 'H', np.tile(ks, len(bs)), np.ones((S, len(H))), pats, P[qi].ravel(), np.full(S, 0.0), 0.95 * wc.ravel(), 1.5 * rect.ravel(), iters=11, T=14.0, waveform='square').reshape(len(bs), len(ks))
    save('expT_wave39', buses=np.array(bs), kappas=np.array(ks), periods=P, A_wc_lin=wc1, A_wc=wc, A_sq=sq, A_rect=rect, A_sim=sim, A_sim_tp0=sim0, conv=np.array(conv))
    print('min sq/rect per kappa: median', np.median(sq.min(2) / rect, 0), 'min', (sq.min(2) / rect).min(0), 'share <1', (sq.min(2) < rect).mean(0)); print('best period med', np.median(P[qi], 0))
    print('sim/lin sq dev %', 100 * np.abs(sim / sq.min(2) - 1).max(), 'wc/sim', np.median(wc / sim, 0), (wc / sim).max(), 'wc/sim tp0 med, max', np.median(wc / sim0, 0), (wc / sim0).max(), 'wc/wc1', np.median(wc / wc1), (wc / wc1).min(), 'min over bus', wc.min(0), rect.min(0), sq.min(2).min(0))
if PART == 'index':
    import itertools
    from numba import njit
    @njit
    def sustained(R, n):
        """max over lines and time of the smallest loading over n consecutive samples"""
        T, L = R.shape; best = 0.0
        for l in range(L):
            lo, hi = 0.0, 0.0
            for t in range(T): hi = max(hi, R[t, l])
            if hi <= best: continue
            lo = best
            for _ in range(40):
                m = 0.5 * (lo + hi); run = 0; hit = False
                for t in range(T):
                    run = run + 1 if R[t, l] >= m else 0
                    if run >= n: hit = True; break
                if hit: lo = m
                else: hi = m
            best = max(best, lo)
        return best
    c = setup('case39'); cl, _ = pasch_setup(c); Hs = [pasch_hypergraph(cl, cf) for cf in itertools.product([0, 1], repeat=len(cl))]
    d = load('expF_predict39'); out = np.zeros(len(d['rows'])); pk = out.copy()
    for s, (b, sg, k, ci, Ta_, tp, A) in enumerate(d['rows']):
        H = Hs[int(ci)]; p = np.zeros(c['N']); p[int(b)] = sg
        LA = LinearAnalysis(c, H, np.ones(len(H)), k, 'H', T=Ta_ + 5.0, dt=1e-3); LA.unit_response(p, Ta_)
        R = np.abs(c['F0'] + A * LA.f1) / c['C']; out[s] = sustained(R, int(round(tp / 1e-3))); pk[s] = R.max()
    save('expT_index39', sustained=out, peak=pk); print('index', f'{time.time() - t0:.0f}s')
if PART == 'mono':
    c = setup('case39'); cl, H = pasch_setup(c); d = load('expA_sweep39'); ks = list(d['kappas']); fac = np.r_[np.linspace(0.3, 0.98, 9), np.linspace(1.02, 3.0, 12)]
    rows = [(int(b), s, k, a, d['A_sim_H'][i, ks.index(k)] * a) for i, (b, s) in enumerate(d['cases']) for k in (0., 10., 40.) for a in fac]; rows = np.array(rows); S = len(rows)
    pats = np.zeros((S, c['N'])); pats[np.arange(S), rows[:, 0].astype(int)] = rows[:, 1]; tr = np.zeros(S, bool)
    for ch in np.array_split(np.arange(S), 6):
        tr[ch] = Batch(c, H, 'H').run(rows[ch, 2], np.ones((len(ch), len(H))), rows[ch, 4], pats[ch], Ta=np.full(len(ch), Ta), tau_p=np.full(len(ch), tau_p), T=6.5)['ntrip'] > 0
    print('mono', S, 'violations', int(np.sum(tr != (rows[:, 3] > 1))), f'{time.time() - t0:.0f}s'); save('expT_mono39', rows=rows, trip=tr)
if PART == 'sim118':
    c = setup('case118'); cl, H = pasch_setup(c); h = load('expH_case118'); ks = h['kappas']; nB = len(h['buses'])
    rest = np.setdiff1d(np.arange(nB), h['simsub']); S = len(rest) * len(ks); pats = np.zeros((S, c['N'])); pats[np.arange(S), np.repeat(h['buses'][rest], len(ks))] = -1
    Al = h['A_lin'][rest].ravel(); out = {}
    for kd in ('H', 'S'):
        out[kd] = np.full((nB, len(ks)), np.nan); out[kd][h['simsub']] = h[f'A_sim_{kd}']
        out[kd][rest] = acrit_sim(c, H, kd, np.tile(ks, len(rest)), np.ones((S, len(H))), pats, np.full(S, Ta), np.full(S, tau_p), 0.85 * Al, 1.15 * Al, iters=8, T=6.5).reshape(len(rest), len(ks))
        print('sim118', kd, f'{time.time() - t0:.0f}s', flush=True)
    save('expT_sim118', A_sim_H=out['H'], A_sim_S=out['S'], buses=h['buses'], kappas=ks)
    print('lin dev max %', 100 * np.abs(h['A_lin'] / out['H'] - 1).max(), 'S vs H', 100 * np.abs(out['S'] / out['H'] - 1).max(), 'Pi', 100 * np.abs(h['A_lin_Pi'] / out['H'] - 1).max())
if PART == 'struct':
    out = {}
    for name in ('case39', 'case118', 'gb29', 'pegase89'):
        c = setup(name); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']; bs = gridbuses(name, c); ks = np.r_[0, np.geomspace(0.5, 1000, 24), 40.]; ks.sort()
        th = c['theta0']; vt = np.array([max(abs(th[a] - th[b]) for a in h for b in h) for h in H]); cd = c['K'] * np.cos(c['Delta0'])
        memb = -np.ones(N, int)
        for g, m in enumerate(cl): memb[list(m)] = g
        a, b = memb[c['src']], memb[c['dst']]; cls = np.where((a >= 0) & (a == b), 0, np.where((a >= 0) | (b >= 0), 1, 2)); cls[c['radial']] = 3
        E = np.zeros((N, len(bs))); E[bs, np.arange(len(bs))] = -1; F = {}
        for kd in ('H', 'Pi'):
            F[kd] = []
            for k in ks:
                L, _ = stiffness(c, H, w, k, kd); D1 = c['D'][:, None]; Mx = np.block([[L, D1], [np.ones((1, N)), np.zeros((1, 1))]])   # L dth + D1 wbar = e, sum dth = 0
                F[kd].append(cd[:, None] * (c['Inc'] @ np.linalg.solve(Mx, np.vstack([E, np.zeros((1, len(bs)))]))[:N]))
            F[kd] = np.array(F[kd])
        dP = E - c['D'][:, None] * E.sum(0) / c['D'].sum(); Finf = np.array([strong_coupling_limit(c, H, w, dP[:, i]) for i in range(len(bs))]).T
        rel = np.abs(F['H'] - F['Pi']).max(axis=(1, 2)); j = list(ks).index(40.); r = np.abs(F['H'][j]) / np.abs(F['H'][0]); sig = np.abs(F['H'][0]) > 1e-3 * np.abs(F['H'][0]).max(0)
        print(name, 'vartheta med/max', np.median(vt).round(3), vt.max().round(3), 'sum w vt^2', (vt**2).sum().round(3), 'max|dF_H-dF_Pi| at 1,40,1000', rel[[np.argmin(abs(ks - x)) for x in (1, 40, 1000)]].round(4),
              '| H kappa=40 share relieved internal', np.mean(r[cls == 0][sig[cls == 0]] < 1).round(3), 'amplified bnd/out', np.mean(r[cls == 1][sig[cls == 1]] > 1).round(3), np.mean(r[cls == 2][sig[cls == 2]] > 1).round(3),
              '| median |dF_H(40)|/|dF(0)| int', np.median(r[cls == 0][sig[cls == 0]]).round(3), 'limit err H at 1000', np.abs(F['H'][-1] - Finf).max().round(4), 'Pi', np.abs(F['Pi'][-1] - Finf).max().round(4), 'relieved H1000', np.mean((np.abs(F['H'][-1]) / np.abs(F['H'][0]))[cls == 0][sig[cls == 0]] < 1).round(3))
        for q, v in dict(ks=ks, F_H=F['H'], F_Pi=F['Pi'], Finf=Finf, cls=cls, vt=vt, buses=np.array(bs)).items(): out[f'{name}_{q}'] = v
    save('expT_struct', **out)
if PART == 'scalar':
    class Scalar(LinearAnalysis):
        """One radius for all edges: r > A max|y1| + max_e [Gamma R(r 1)]_e, with the same Gamma, remainder and timers."""
        def barrier(self, Aamp, maxit=5000, cap=3.0):
            p = Aamp * np.abs(self.y1).max(); r = p; ga, gb = self.GQa.sum(1), self.GQb.sum(1)
            for _ in range(maxit):
                n = p + np.max(ga * r * r + gb * r ** 3)
                if not np.isfinite(n) or n > cap: return False, None, None
                if abs(n - r) <= 1e-13 * (1 + r): r = n; break
                r = n
            else: return False, None, None
            r = r * (1 + 1e-6) + 1e-12; err = ga * r * r + gb * r ** 3
            return (True, np.full(self.Psi.shape[0], r), err) if p + err.max() < r else (False, None, None)
    out = {}
    for name in ('case39', 'case118', 'gb29', 'pegase89'):
        ref = load(f'expT_bounds_{name}'); c = setup(name); cl, H = pasch_setup(c); w = np.ones(len(H)); N = c['N']; dt = DT[name]; ok = ~c['radial']
        mm = c['margin'][ok].min(); mp, mn = c['C'] - c['F0'], c['C'] + c['F0']; dec = np.exp(-dt / 0.5); res = np.full((len(ref['cases']), len(ref['kappas']), 4), np.nan)
        for j, k in enumerate(ref['kappas']):
            LA = Scalar(c, H, w, k, 'H', T=8.0 if name == 'case39' else 6.0, dt=dt); LA.gamma(); L, _ = stiffness(c, H, w, k, 'H')
            Mx = np.block([[L, c['D'][:, None]], [np.ones((1, N)), np.zeros((1, 1))]])
            for i, (b, sg) in enumerate(ref['cases']):
                p = np.zeros(N); p[int(b)] = sg; LA.unit_response(p, Ta); f = np.ascontiguousarray(LA.f1); lo, hi = 0.0, ref['A_lin'][i, j]
                for _ in range(16):
                    m = 0.5 * (lo + hi); e = LA.eta(m)
                    if e is not None and not fast.timer_trips(f, c['F0'], c['C'], e, m, 1.0, tau_p, dt, dec): lo = m
                    else: hi = m
                e = LA.eta(ref['A_lin'][i, j]); dF = c['K'] * np.cos(c['Delta0']) * (c['Inc'] @ np.linalg.solve(Mx, np.r_[p, 0])[:N])
                res[i, j] = lo, np.nan if e is None else e[ok].max() / mm, 1 / np.max(np.maximum(f / mp, -f / mn)[:, ok]), 1 / np.max(np.maximum(dF / mp, -dF / mn)[ok])
        out[name] = res; print('scalar', name, 'A_lo scalar/vector med', np.round(np.median(res[..., 0] / ref['A_lo'], 0), 3), 'max', (res[..., 0] / ref['A_lo']).max(), 'gamma<1', (res[..., 1] < 1).sum(), 'vector', (ref['gamma'] < 1).sum(), f'{time.time() - t0:.0f}s', flush=True)
    save('expT_scalar', columns=np.array(['A_lo_scalar', 'gamma_scalar', 'A_first_overload', 'A_qs']), **out)
