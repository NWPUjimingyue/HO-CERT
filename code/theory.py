"""
theory.py -- computable quantities for the certified finite-horizon analysis.

Notation (see manuscript Sec. 4):
  z = (dtheta, domega),  z' = A z + Ebar a(t) + G(z)
  Psi : output map dtheta -> edge deviations  [lines: B^T ; hyperedge apexes: (2e_i-e_j-e_k)/2]
  ||dtheta||_E = ||Psi dtheta||_inf
  remainder |r_i| <= rho^2 * ca_i + rho^3 * cb_i  when ||dtheta||_E <= rho
     ca_i = 1/2 sum_{l ni i} K_l |sin Delta*_l| + 2 kappa sum_{h ni i} w_h |sin phi*_{h,i}|
     cb_i = 1/6 sum_{l ni i} K_l                 + 4/3 kappa sum_{h ni i} w_h
  Gamma_{a,r}(T) = int_0^T sum_i |Y_{r i}(s)| ca_i ds,   Y(s) = Psi Pi_theta e^{As} [0; M^{-1}]
  barrier: if exists rho with psi(T) + Gamma_a rho^2 + Gamma_b rho^3 < rho  ->  ||dtheta(t)||_E < rho on [0,T]
"""
import numpy as np
from scipy.linalg import expm
from hogrid import apex_list, L_H_matrix


def stiffness(c, H, w, kappa, kind='H', alive=None):
    """Linearised stiffness L = L_K + kappa * L_G at theta* (kind in P, Pi, S, H)."""
    th = c['theta0']; Inc = c['Inc']; K = c['K'].copy()
    if alive is not None:
        K = K * alive
    LK = Inc.T @ np.diag(K * np.cos(Inc @ th)) @ Inc
    if kind == 'P' or kappa == 0 or len(H) == 0:
        return LK, LK * 0
    N = c['N']
    if kind in ('H', 'S'):           # S is Jacobian-matched by construction
        LG = L_H_matrix(N, H, w, th)
    elif kind == 'Pi':
        LG = L_H_matrix(N, H, w, np.zeros(N))  # zero-angle linearisation = weighted 2-section Laplacian
        # Pi actually linearises to sum W_ij cos(Delta*_ij) (e_i - e_j); compute exactly:
        LG = np.zeros((N, N))
        for h, i, j, k in apex_list(H):
            for o in (j, k):
                cf = w[h] * np.cos(th[i] - th[o])
                LG[i, i] += cf; LG[i, o] -= cf
    return LK + kappa * LG, LG


def state_matrix(c, L, alive=None):
    N = c['N']; Minv = 1.0 / c['M']
    K = c['K'] if alive is None else c['K'] * alive
    Dtot = np.diag(c['D']) + c['Inc'].T @ np.diag(c.get('c_d', 0.0) * K) @ c['Inc']
    A = np.zeros((2 * N, 2 * N))
    A[:N, N:] = np.eye(N)
    A[N:, :N] = -Minv[:, None] * L
    A[N:, N:] = -Minv[:, None] * Dtot
    return A


def output_rows(c, H, include_lines=None):
    """Psi: rows for lines (B^T) and hyperedge-apex rows ((2e_i-e_j-e_k)/2)."""
    N = c['N']; Inc = c['Inc']
    rows = [Inc] if include_lines is None else [Inc[include_lines]]
    if len(H):
        ap = apex_list(H)
        Ph = np.zeros((len(ap), N))
        Ph[np.arange(len(ap)), ap[:, 1]] += 1.0
        Ph[np.arange(len(ap)), ap[:, 2]] -= 0.5
        Ph[np.arange(len(ap)), ap[:, 3]] -= 0.5
        rows.append(Ph)
    return np.vstack(rows)


def remainder_weights(c, H, w, kappa, alive=None):
    N = c['N']; th = c['theta0']
    K = c['K'] if alive is None else c['K'] * alive
    sD = np.abs(np.sin(c['Inc'] @ th))
    ca = np.zeros(N); cb = np.zeros(N)
    for l, (a, b) in enumerate(zip(c['src'], c['dst'])):
        for i in (a, b):
            ca[i] += 0.5 * K[l] * sD[l]; cb[i] += K[l] / 6.0
    if kappa > 0 and len(H):
        for h, i, j, k in apex_list(H):
            sp = abs(np.sin(2 * th[i] - th[j] - th[k]))
            ca[i] += 2 * kappa * w[h] * sp; cb[i] += (4.0 / 3.0) * kappa * w[h]
    return ca, cb


class LinearAnalysis:
    """Precomputes unit-amplitude responses and Gamma integrals on [0,T]."""

    def __init__(self, c, H, w, kappa, kind='H', T=10.0, dt=2e-3, alive=None):
        self.c = c; self.H = H; self.w = np.asarray(w, float); self.kappa = kappa; self.kind = kind
        self.T = T; self.dt = dt; N = c['N']
        L, _ = stiffness(c, H, self.w, kappa, kind, alive)
        self.L = L
        self.A = state_matrix(c, L, alive)
        self.Phi = expm(self.A * dt)
        # ZOH input matrix via Van Loan block exponential
        n = 2 * N
        Ebar = np.zeros((n, N)); Ebar[N:, :] = np.diag(1.0 / c['M'])
        Blk = np.zeros((n + N, n + N)); Blk[:n, :n] = self.A * dt; Blk[:n, n:] = Ebar * dt
        E = expm(Blk)
        self.Gd = E[:n, n:]
        self.Ebar = Ebar
        self.Psi = output_rows(c, H if kind in ('H', 'S', 'Pi') and kappa > 0 else [])
        self.nl = len(c['K'])
        self.alive = np.ones(self.nl) if alive is None else alive
        self.nsteps = int(round(T / dt))
        self.t = np.arange(self.nsteps + 1) * dt

    def unit_response(self, pattern, Ta, t0=0.0, waveform='rect'):
        """Edge-deviation response y(t) (rows of Psi) to a(t) = g(t) * pattern, unit amplitude."""
        N = self.c['N']; x = np.zeros(2 * N)
        Y = np.zeros((self.nsteps + 1, self.Psi.shape[0]))
        for n in range(self.nsteps):
            tm = (n + 0.5) * self.dt
            if waveform == 'rect':
                g = 1.0 if (t0 <= tm < t0 + Ta) else 0.0
            elif waveform == 'ramp':
                g = np.clip((tm - t0) / max(Ta, 1e-9), 0, 1) * (t0 <= tm < t0 + 2 * Ta)
            elif waveform == 'sine':
                g = np.sin(2 * np.pi * (tm - t0) / max(Ta, 1e-9)) * (t0 <= tm < t0 + 5.0)
            elif waveform == 'square':       # switching attack of period Ta, active for 10 s
                g = np.sign(np.sin(2 * np.pi * (tm - t0) / Ta)) * (t0 <= tm < t0 + 10.0)
            x = self.Phi @ x + self.Gd @ (g * pattern)
            Y[n + 1] = self.Psi @ x[:N]
        self.y1 = Y
        th = self.c['theta0']; Dl = self.c['Inc'] @ th
        self.f1 = Y[:, :self.nl] * (self.c['K'] * self.alive * np.cos(Dl))[None, :]   # linear flow response (unit A)
        self.psi1 = np.max(np.abs(Y))
        return self.f1

    def gamma(self):
        """Gamma_{r i}(T) = int_0^T |Y_{r i}(s)| ds  (rows of Psi x nodes), Y(s) = Psi Pi_theta e^{As} [0; M^{-1}];
        and remainder coefficient matrices Qa, Qb (nodes x rows):  R_i(rho) = (Qa rho^2 + Qb rho^3)_i."""
        c = self.c; N = c['N']
        Z = np.zeros((2 * N, N)); Z[N:, :] = np.diag(1.0 / c['M'])
        G = np.zeros((self.Psi.shape[0], N))
        prev = np.abs(self.Psi @ Z[:N])
        for n in range(self.nsteps):
            Z = self.Phi @ Z
            cur = np.abs(self.Psi @ Z[:N])
            G += 0.5 * self.dt * (prev + cur)
            prev = cur
        G = G * 1.01          # 1% safety margin on the quadrature (observed step sensitivity <= 0.11%)
        self.G = G
        th = c['theta0']; Dl = c['Inc'] @ th
        K = c['K'] * self.alive
        nr = self.Psi.shape[0]; nl = self.nl
        Qa = np.zeros((N, nr)); Qb = np.zeros((N, nr))
        for l, (a, b) in enumerate(zip(c['src'], c['dst'])):
            for i in (a, b):
                Qa[i, l] += 0.5 * K[l] * abs(np.sin(Dl[l])); Qb[i, l] += K[l] / 6.0
        if self.kind == 'H' and self.kappa > 0 and len(self.H):
            for r, (h, i, j, k) in enumerate(apex_list(self.H)):
                sp = abs(np.sin(2 * th[i] - th[j] - th[k]))
                Qa[i, nl + r] += 2 * self.kappa * self.w[h] * sp
                Qb[i, nl + r] += (4.0 / 3.0) * self.kappa * self.w[h]
        self.Qa, self.Qb = Qa, Qb
        self.GQa, self.GQb = G @ Qa, G @ Qb
        return G

    def barrier(self, Aamp, maxit=2000, cap=3.0):
        """Vector barrier certificate. Least rho >= psi + G R(rho). Returns (ok, rho, err)."""
        psi = Aamp * np.max(np.abs(self.y1), axis=0)
        rho = psi.copy()
        for it in range(maxit):
            new = psi + self.GQa @ rho ** 2 + self.GQb @ rho ** 3
            if not np.all(np.isfinite(new)) or new.max() > cap:
                return False, None, None
            if np.max(np.abs(new - rho)) <= 1e-13 * (1 + rho.max()):
                rho = new; break
            rho = new
        else:
            return False, None, None
        rho_s = rho * (1 + 1e-6) + 1e-12
        err = self.GQa @ rho_s ** 2 + self.GQb @ rho_s ** 3
        if not np.all(psi + err < rho_s):
            return False, None, None
        return True, rho_s, err

    def eta(self, Aamp):
        ok, rho, err = self.barrier(Aamp)
        if not ok:
            return None
        c = self.c; Dl = c['Inc'] @ c['theta0']; K = c['K'] * self.alive; nl = self.nl
        rl = rho[:nl]
        return K * (np.abs(np.cos(Dl)) * err[:nl] + 0.5 * np.abs(np.sin(Dl)) * rl ** 2 + rl ** 3 / 6)

    def envelopes(self, Aamp):
        e = self.eta(Aamp)
        if e is None:
            return False, None, None
        lin = Aamp * np.abs(self.f1)
        return True, lin + e[None, :], lin - e[None, :]

    def timer_scan(self, Aarr, eta=None, sgn=1.0, tau_r=0.5, margin=None):
        """Max relay-timer value per (line, amplitude) for the signed overload test
             upper (sgn=+1, 'overload possible'):  F*+A f+eta >= C  or  F*+A f-eta <= -C
             lower (sgn=-1, 'overload certain')  :  F*+A f-eta >= C  or  F*+A f+eta <= -C
           (eta=None -> first-order prediction).  Aarr: (nA,), eta: (L, nA)."""
        c = self.c
        C = c['C'] if margin is None else np.abs(c['F0']) + margin
        F0 = c['F0'][:, None]; Cc = C[:, None]
        f = self.f1
        L = f.shape[1]; nA = len(Aarr)
        E = np.zeros((L, nA)) if eta is None else eta
        q = np.zeros((L, nA)); qmax = np.zeros((L, nA))
        dec = np.exp(-self.dt / tau_r)
        Ar = np.asarray(Aarr, float)[None, :]
        for n in range(f.shape[0]):
            Fn = F0 + f[n][:, None] * Ar
            ov = ((Fn + sgn * E) >= Cc) | ((Fn - sgn * E) <= -Cc)
            q = np.where(ov, q + self.dt, q * dec)
            np.maximum(qmax, q, out=qmax)
        return qmax

    def certified_safe(self, Aamp, tau_p, margin=None, tau_r=0.5):
        e = self.eta(Aamp)
        if e is None:
            return False
        qq = self.timer_scan([Aamp], e[:, None], +1.0, tau_r, margin)
        return not ((qq >= tau_p - 1e-12) & (qq > 0)).any()

    def A_lin(self, tau_p, margin=None, tau_r=0.5, Amin=1e-3, Amax=100.0, return_line=False):
        """Linearised-hybrid threshold: smallest A for which the relay timer driven by A|f_l(t)| reaches tau_p."""
        Ag = np.geomspace(Amin, Amax, 120)
        qm = self.timer_scan(Ag, tau_r=tau_r, margin=margin)
        tr = ((qm >= tau_p - 1e-12) & (qm > 0)).any(0)
        if not tr.any():
            return (np.inf, -1) if return_line else np.inf
        k = np.argmax(tr)
        lo = Ag[k - 1] if k > 0 else 0.0; hi = Ag[k]
        for _ in range(3):
            Ag2 = np.linspace(lo, hi, 17)
            qm2 = self.timer_scan(Ag2, tau_r=tau_r, margin=margin)
            tr2 = ((qm2 >= tau_p - 1e-12) & (qm2 > 0)).any(0)
            k2 = np.argmax(tr2)
            lo, hi = (Ag2[k2 - 1] if k2 > 0 else lo), Ag2[k2]
            line = int(np.argmax(qm2[:, k2]))
        return (hi, line) if return_line else hi

    def bounds(self, tau_p, margin=None, tau_r=0.5, nA=80):
        """Certified A_lo (largest A with certified no-trip, monotone) and A_up (smallest A with certified trip)."""
        Al = self.A_lin(tau_p, margin, tau_r)
        if not np.isfinite(Al):
            return np.inf, np.inf
        Ag = np.linspace(0.02 * Al, 1.5 * Al, nA)
        etas = []; valid = []
        for A in Ag:
            e = self.eta(A)
            valid.append(e is not None); etas.append(e if e is not None else np.zeros(self.nl))
        valid = np.array(valid); E = np.array(etas).T
        qU = self.timer_scan(Ag, E, +1.0, tau_r, margin)
        safe = valid & ~((qU >= tau_p - 1e-12) & (qU > 0)).any(0)
        # certified lower bound: largest A such that all smaller grid points are safe
        if not safe[0]:
            A_lo = 0.0
        else:
            k = np.argmin(safe) if not safe.all() else len(Ag)
            A_lo = Ag[k - 1]
            if k < len(Ag):   # refine
                lo, hi = Ag[k - 1], Ag[k]
                for _ in range(12):
                    mid = 0.5 * (lo + hi); e = self.eta(mid)
                    ok = e is not None and not (lambda qq: ((qq >= tau_p - 1e-12) & (qq > 0)).any())(self.timer_scan([mid], e[:, None], +1.0, tau_r, margin))
                    lo, hi = (mid, hi) if ok else (lo, mid)
                A_lo = lo
        qL = self.timer_scan(Ag, E, -1.0, tau_r, margin)
        trip = valid & ((qL >= tau_p - 1e-12) & (qL > 0)).any(0)
        if not trip.any():
            return A_lo, np.inf
        kk = int(np.argmax(trip)); hi = Ag[kk]; lo = Ag[kk - 1] if kk > 0 else 0.0
        for _ in range(12):     # local refinement of the first certified-trip amplitude
            mid = 0.5 * (lo + hi); e = self.eta(mid)
            ok = e is not None and (lambda qq: ((qq >= tau_p - 1e-12) & (qq > 0)).any())(self.timer_scan([mid], e[:, None], -1.0, tau_r, margin))
            lo, hi = (lo, mid) if ok else (mid, hi)
        return A_lo, hi


# ----------------------------------------------------------------------------- structural sensitivity
def virtual_edges(c, H, w):
    """Weighted 2-section: virtual edges e=(i,j) with multiplicity omega_e."""
    from itertools import combinations
    W = {}
    for h, t in enumerate(H):
        for a, b in combinations(sorted(t), 2):
            W[(a, b)] = W.get((a, b), 0.0) + w[h]
    keys = sorted(W)
    return keys, np.array([W[k] for k in keys])


def ho_ptdf_sensitivity(c, H, w, dP, alive=None):
    """Quasi-static first-order sensitivity d(dF_l)/d kappa at kappa=0 and alignment index chi_l (Theorem 5(i)).
    dP: injection change net of the primary response, P_D e with P_D = I - D 1 1^T / 1^T D 1.
    The group injections L_H dtheta are balanced by the same projector P_D, which matters only for
    non-reciprocal layers (unequal dispatch phases inside a triad)."""
    th = c['theta0']; Inc = c['Inc']; K = c['K'] if alive is None else c['K'] * alive
    cosD = np.cos(Inc @ th)
    LK = Inc.T @ np.diag(K * cosD) @ Inc
    Lp = np.linalg.pinv(LK)
    dth = Lp @ dP
    dF = K * cosD * (Inc @ dth)
    LH0 = L_H_matrix(c['N'], H, w, th)       # exact linearisation incl. cos factors
    v = LH0 @ dth
    v = v - c['D'] * v.sum() / c['D'].sum()  # P_D: the primary response absorbs the net group injection
    ddth = -Lp @ v
    ddF = K * cosD * (Inc @ ddth)
    chi = np.sign(dF) * ddF                   # >0 : |dF_l| grows with kappa
    return dF, ddF, chi


def strong_coupling_limit(c, H, w, dP):
    """kappa -> infinity quasi-static limit: contract hyperedge components (kernel of L_H at zero angles)."""
    import networkx as nx
    N = c['N']; G = nx.Graph(); G.add_nodes_from(range(N))
    for t in H:
        G.add_edges_from([(t[0], t[1]), (t[1], t[2]), (t[0], t[2])])
    comps = list(nx.connected_components(G))
    Q = np.zeros((N, len(comps)))
    for k, cc in enumerate(comps):
        Q[list(cc), k] = 1.0
    th = c['theta0']; Inc = c['Inc']; K = c['K']; cosD = np.cos(Inc @ th)
    LK = Inc.T @ np.diag(K * cosD) @ Inc
    Lr = Q.T @ LK @ Q
    dth = Q @ np.linalg.pinv(Lr) @ (Q.T @ dP)
    return K * cosD * (Inc @ dth)
