"""Compiled relay-timer scans for the additional experiments (expT_review.py); same logic as LinearAnalysis.timer_scan."""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def timer_trips(f, F0, C, e, A, sgn, tau_p, dt, dec):
    """True if the timer of some line reaches tau_p at amplitude A (sgn=+1: overload possible, -1: overload certain)."""
    nt, L = f.shape
    q = np.zeros(L)
    for n in range(nt):
        for l in range(L):
            F = F0[l] + A * f[n, l]
            if F + sgn * e[l] >= C[l] or F - sgn * e[l] <= -C[l]:
                q[l] += dt
                if q[l] >= tau_p - 1e-12: return True
            else:
                q[l] *= dec
    return False


def a_lin(f, c, tau_p, dt, hi=1e3, tau_r=0.5, it=45):
    """First-order threshold by bisection (the timer peak is monotone in A)."""
    z = np.zeros(f.shape[1]); dec = np.exp(-dt / tau_r); lo = 0.0
    if not timer_trips(f, c['F0'], c['C'], z, hi, 1.0, tau_p, dt, dec): return np.inf
    for _ in range(it):
        m = 0.5 * (lo + hi)
        if timer_trips(f, c['F0'], c['C'], z, m, 1.0, tau_p, dt, dec): hi = m
        else: lo = m
        if hi - lo < 1e-6 * hi: break
    return hi


def bounds(LA, c, tau_p, Al, tau_r=0.5):
    """(A_lo, A_up, gamma(A_lin), A_feas / A_lin); A_lo by bisection (interval property), A_up by a scan and refinement."""
    dec = np.exp(-LA.dt / tau_r); f = np.ascontiguousarray(LA.f1); mm = c['margin'][~c['radial']].min()
    def safe(A):
        e = LA.eta(A); return e is not None and not timer_trips(f, c['F0'], c['C'], e, A, 1.0, tau_p, LA.dt, dec)
    def trip(A):
        e = LA.eta(A); return e is not None and timer_trips(f, c['F0'], c['C'], e, A, -1.0, tau_p, LA.dt, dec)
    lo, hi = 0.0, Al
    for _ in range(18):
        m = 0.5 * (lo + hi)
        if safe(m): lo = m
        else: hi = m
    A_lo = lo; A_up = np.inf; g = np.linspace(Al, 1.6 * Al, 61)
    for i, A in enumerate(g):
        if LA.eta(A) is None: break
        if trip(A):
            a, b = (g[i - 1] if i else Al), A
            for _ in range(10):
                m = 0.5 * (a + b)
                if trip(m): b = m
                else: a = m
            A_up = b; break
    e = LA.eta(Al); gam = np.nan if e is None else e[~c['radial']].max() / mm
    a, b = 0.0, 20 * Al
    for _ in range(18):
        m = 0.5 * (a + b)
        if LA.barrier(m)[0]: a = m
        else: b = m
    return A_lo, A_up, gam, a / Al
