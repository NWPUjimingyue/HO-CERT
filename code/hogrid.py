import os
"""
hogrid.py -- Hybrid swing / higher-order group-control / protection simulator.

Model (per-unit, rad, s):
    theta_i' = omega_i
    M_i omega_i' = P_i - D_i omega_i - sum_l Inc[l,i] s_l K_l sin(Delta_l)
                   + u^G_i(theta) + u^a_i(t)
Group control variants (kappa >= 0):
    'P'  : pairwise baseline, u^G = 0
    'H'  : higher-order (triadic) deviation control
           u^G_i = -kappa sum_{h ni i} w_h [sin phi_{h,i} - sin phi*_{h,i}],
           phi_{h,i} = 2 theta_i - theta_j - theta_k
    'Pi' : projection surrogate, pairwise with weights of weighted 2-section
    'S'  : Jacobian-matched pairwise surrogate (asymmetric weights)
Protection: definite-time overload relay with integrating timer q_l,
    q_l' = 1 if |F_l| >= C_l ; q_l' = -q_l / tau_r otherwise ; trip when q_l >= tau_p.
"""
import numpy as np
import networkx as nx
from itertools import combinations

DATA = os.environ.get('HOCERT_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
OMEGA_S = 2 * np.pi * 60.0


# ----------------------------------------------------------------------------- cases
def _load_matpower_like(name):
    br = np.loadtxt(f'{DATA}/{name}_branch.csv', delimiter=',')
    bus = np.loadtxt(f'{DATA}/{name}_bus.csv', delimiter=',')
    gen = np.loadtxt(f'{DATA}/{name}_gen.csv', delimiter=',')
    N = bus.shape[0]
    idx = {int(b): i for i, b in enumerate(bus[:, 0])}
    # merge parallel branches (parallel susceptances add)
    Kd = {}
    for f, t, r, x, b in br:
        a, c = idx[int(f)], idx[int(t)]
        key = (min(a, c), max(a, c))
        Kd[key] = Kd.get(key, 0.0) + 1.0 / x
    keys = sorted(Kd)
    src = np.array([k[0] for k in keys]); dst = np.array([k[1] for k in keys])
    K = np.array([Kd[k] for k in keys])
    Pd = bus[:, 2] / 100.0
    Pg = np.zeros(N)
    for b, p in gen:
        Pg[idx[int(b)]] += p / 100.0
    isgen = np.zeros(N, bool)
    for b, _ in gen:
        isgen[idx[int(b)]] = True
    return dict(name=name, N=N, src=src, dst=dst, K=K, Pd=Pd, Pg=Pg, isgen=isgen,
                labels=bus[:, 0].astype(int))


def two_area_toy():
    """12-bus two-area test grid used for theorem validation."""
    N = 12
    edges = []
    # area 1 (0..5): ring + chords ; area 2 (6..11) same
    for off in (0, 6):
        ring = [(off + i, off + (i + 1) % 6) for i in range(6)]
        edges += ring + [(off + 0, off + 3)]
    ties = [(2, 7), (4, 9)]
    edges += ties
    src = np.array([e[0] for e in edges]); dst = np.array([e[1] for e in edges])
    K = np.full(len(edges), 8.0)
    K[-2:] = 5.0
    Pg = np.zeros(N); Pd = np.zeros(N)
    gens = [0, 3, 5]
    for g in gens: Pg[g] = 1.6
    loads = [6, 7, 8, 9, 10, 11, 1, 2, 4]
    tot = Pg.sum()
    w = np.array([1.2, 1.0, 1.0, 1.2, 0.8, 0.8, 0.3, 0.3, 0.4])
    for l, wi in zip(loads, w): Pd[l] = tot * wi / w.sum()
    isgen = np.zeros(N, bool); isgen[gens] = True
    return dict(name='toy12', N=N, src=src, dst=dst, K=K, Pd=Pd, Pg=Pg, isgen=isgen,
                labels=np.arange(1, N + 1))


def load_case(name, load_scale=1.0):
    if name == 'toy12':
        c = two_area_toy()
    else:
        c = _load_matpower_like(name)
    c['Pd'] = c['Pd'] * load_scale
    # lossless rebalancing: scale generation to load
    c['Pg'] = c['Pg'] * c['Pd'].sum() / c['Pg'].sum()
    c['P'] = c['Pg'] - c['Pd']
    return c


F_NOMINAL = {'gb29': 50.0, 'pegase89': 50.0}   # European / GB grids; IEEE cases are 60 Hz


def dynamic_params(c, H_gen=5.0, H_load=1.0, droop=0.05, load_damp=1.5, M_floor=0.02,
                   D_floor=0.005, rng=None, H_spread=0.0, c_d=0.005):
    """Inertia/damping in p.u. (power) * s^2/rad and p.u. * s/rad."""
    N = c['N']
    OMEGA_S = 2 * np.pi * F_NOMINAL.get(c['name'], 60.0)
    S = np.where(c['isgen'], np.maximum(1.2 * c['Pg'], 1.0), 0.0)
    Hg = np.full(N, H_gen)
    if rng is not None and H_spread > 0:
        Hg = Hg * np.exp(H_spread * rng.standard_normal(N))
    M = np.where(c['isgen'], 2 * Hg * S / OMEGA_S, 2 * H_load * c['Pd'] / OMEGA_S)
    M = np.maximum(M, M_floor)
    D = np.where(c['isgen'], S / (droop * OMEGA_S), 0.0) + load_damp * c['Pd'] / OMEGA_S
    D = np.maximum(D, D_floor)
    c['M'] = M; c['D'] = D
    c['c_d'] = c_d
    return c


# ----------------------------------------------------------------------------- power flow
def incidence(N, src, dst):
    L = len(src)
    Inc = np.zeros((L, N))
    Inc[np.arange(L), src] = 1.0
    Inc[np.arange(L), dst] = -1.0
    return Inc


def operating_point(c, tol=1e-12, maxit=50):
    """Lossless AC power flow  P = Inc^T diag(K) sin(Inc theta), slack = bus 0 angle 0."""
    N = c['N']; Inc = incidence(N, c['src'], c['dst']); K = c['K']; P = c['P']
    Lap = Inc.T @ np.diag(K) @ Inc
    th = np.zeros(N)
    th[1:] = np.linalg.solve(Lap[1:, 1:], P[1:])          # DC initial guess
    for _ in range(maxit):
        Dl = Inc @ th
        mis = Inc.T @ (K * np.sin(Dl)) - P
        if np.max(np.abs(mis)) < tol:
            break
        J = Inc.T @ np.diag(K * np.cos(Dl)) @ Inc
        th[1:] -= np.linalg.solve(J[1:, 1:], mis[1:])
    Dl = Inc @ th
    assert np.max(np.abs(Dl)) < np.pi / 2, 'operating point outside cos>0 region'
    c['Inc'] = Inc; c['theta0'] = th; c['F0'] = K * np.sin(Dl); c['Delta0'] = Dl
    return c


def set_capacity(c, alpha=0.3, floor=0.5):
    """C_l = (1+alpha) * max(|F*_l|, floor)  (floor in p.u.)."""
    c['C'] = (1 + alpha) * np.maximum(np.abs(c['F0']), floor)
    c['margin'] = c['C'] - np.abs(c['F0'])
    return c


# ----------------------------------------------------------------------------- hypergraphs
PASCH_A = [(0, 1, 2), (0, 3, 4), (1, 3, 5), (2, 4, 5)]
PASCH_B = [(0, 1, 3), (0, 2, 4), (1, 2, 5), (3, 4, 5)]


def pasch_check():
    pa = sorted(tuple(sorted(p)) for t in PASCH_A for p in combinations(t, 2))
    pb = sorted(tuple(sorted(p)) for t in PASCH_B for p in combinations(t, 2))
    assert pa == pb and len(set(pa)) == 12
    return True


def pasch_hypergraph(clusters, states):
    """clusters: list of 6-tuples of node ids; states: list of 0/1 selecting trade A/B."""
    H = []
    for cl, s in zip(clusters, states):
        pat = PASCH_A if s == 0 else PASCH_B
        for t in pat:
            H.append(tuple(sorted(cl[i] for i in t)))
    return H


def local_triads(c, radius=2):
    G = nx.Graph(); G.add_nodes_from(range(c['N']))
    G.add_edges_from(zip(c['src'], c['dst']))
    dist = dict(nx.all_pairs_shortest_path_length(G, cutoff=radius))
    cand = []
    for i, j, k in combinations(range(c['N']), 3):
        if j in dist[i] and k in dist[i] and k in dist[j]:
            cand.append((i, j, k))
    return cand


def sample_hypergraph(cand, m, eta_target, rng, nodes_weight=None):
    """Sequential sampler with tunable pair-overlap.  With prob eta_target pick a
    candidate triad sharing >=1 pair with the current hypergraph, else one sharing none."""
    H = []; pairs = {}
    cand = list(cand)
    for _ in range(m):
        def shares(t):
            return any(tuple(sorted(p)) in pairs for p in combinations(t, 2))
        if H and rng.random() < eta_target:
            pool = [t for t in cand if t not in H and shares(t)]
        else:
            pool = [t for t in cand if t not in H and not shares(t)]
        if not pool:
            pool = [t for t in cand if t not in H]
        t = pool[rng.integers(len(pool))]
        H.append(t)
        for p in combinations(t, 2):
            p = tuple(sorted(p)); pairs[p] = pairs.get(p, 0) + 1
    return H


def overlap_eta(H):
    """eta = 1 - |distinct pairs| / (3 |H|)  (pair redundancy of the 2-section)."""
    if not H:
        return 0.0
    pairs = set(tuple(sorted(p)) for t in H for p in combinations(t, 2))
    return 1.0 - len(pairs) / (3.0 * len(H))


# ----------------------------------------------------------------------------- model assembly
def apex_list(H):
    """For each hyperedge and each member as apex -> (h, apex, o1, o2)."""
    out = []
    for h, (a, b, cc) in enumerate(H):
        out += [(h, a, b, cc), (h, b, a, cc), (h, cc, a, b)]
    return np.array(out, dtype=int).reshape(-1, 4)


def L_H_matrix(N, H, w, theta):
    """Linearisation of triadic coupling at theta: (L_H)_{ii}=2 sum c_{h,i}, (L_H)_{ij}=-sum c_{h,i}."""
    Lh = np.zeros((N, N))
    ap = apex_list(H)
    for h, i, j, k in ap:
        cf = w[h] * np.cos(2 * theta[i] - theta[j] - theta[k])
        Lh[i, i] += 2 * cf; Lh[i, j] -= cf; Lh[i, k] -= cf
    return Lh


def pair_weights(N, H, w, theta, kind):
    """Ordered-pair weights W_ij for the pairwise surrogates.
    kind='Pi' : weighted 2-section (symmetric), W_ij = sum_{h ni i,j} w_h
    kind='S'  : Jacobian-matched, W_ij = sum_{h ni i,j} w_h cos(phi*_{h,i}) / cos(theta_i-theta_j)"""
    W = {}
    ap = apex_list(H)
    for h, i, j, k in ap:
        for o in (j, k):
            if kind == 'Pi':
                val = w[h]
            else:
                val = w[h] * np.cos(2 * theta[i] - theta[j] - theta[k]) / np.cos(theta[i] - theta[o])
            W[(i, o)] = W.get((i, o), 0.0) + val
    keys = sorted(W)
    I = np.array([k[0] for k in keys], dtype=int); J = np.array([k[1] for k in keys], dtype=int)
    return I, J, np.array([W[k] for k in keys])


# ----------------------------------------------------------------------------- batch simulator
class Batch:
    """Vectorised RK4 simulation of B scenarios that share network + candidate hyperedge set.

    Per-scenario arrays: kappa (B,), wmask (B,nH) hyperedge weights, attack amplitude (B,),
    attack pattern (B,N), attack duration (B,), tau_p (B,), model kind (single per batch).
    """

    def __init__(self, c, H, kind='H', dt=1e-3, theta_cal=None):
        self.c = c; self.N = c['N']; self.H = list(H); self.kind = kind; self.dt = dt
        self.theta_cal = c['theta0'] if theta_cal is None else theta_cal
        self.src, self.dst, self.K = c['src'], c['dst'], c['K']
        self.Inc = c['Inc']; self.th0 = c['theta0']
        self.ap = apex_list(self.H) if len(self.H) else np.zeros((0, 4), int)
        if len(self.H):
            th = self.th0
            self.phi0 = 2 * th[self.ap[:, 1]] - th[self.ap[:, 2]] - th[self.ap[:, 3]]
            self.sinphi0 = np.sin(self.phi0)
            self.ApexInc = np.zeros((len(self.ap), self.N)); self.ApexInc[np.arange(len(self.ap)), self.ap[:, 1]] = 1

    def setup_pairwise(self, w_per_scenario):
        """Pairwise surrogate weights (Pi or S) for each scenario: stack all ordered pairs."""
        B = w_per_scenario.shape[0]
        # union of ordered pairs
        pairs = sorted(set((i, o) for _, i, j, k in self.ap for o in (j, k)))
        pidx = {p: n for n, p in enumerate(pairs)}
        self.pI = np.array([p[0] for p in pairs]); self.pJ = np.array([p[1] for p in pairs])
        Wb = np.zeros((B, len(pairs)))
        th = self.theta_cal
        for h, i, j, k in self.ap:
            for o in (j, k):
                if self.kind == 'Pi':
                    val = 1.0
                else:
                    val = np.cos(2 * th[i] - th[j] - th[k]) / np.cos(th[i] - th[o])
                Wb[:, pidx[(i, o)]] += w_per_scenario[:, h] * val
        self.Wb = Wb
        # map hyperedge weights -> pair weights (for supervision updates)
        Mmap = np.zeros((len(self.H), len(pairs)))
        for h, i, j, k in self.ap:
            for o in (j, k):
                val = 1.0 if self.kind == 'Pi' else np.cos(2 * th[i] - th[j] - th[k]) / np.cos(th[i] - th[o])
                Mmap[h, pidx[(i, o)]] += val
        self.Mmap = Mmap
        d0 = self.th0[self.pI] - self.th0[self.pJ]   # references always at the actual dispatch (deviation form)
        self.sind0 = np.sin(d0)
        self.PairInc = np.zeros((len(pairs), self.N)); self.PairInc[np.arange(len(pairs)), self.pI] = 1

    def run(self, kappa, wmask, A, pattern, Ta, tau_p, T=20.0, alpha_cap=None, tau_r=0.5,
            t0=0.5, record=None, noise=None, rng=None, P_override=None, C_override=None,
            stop_on_first_trip=False, waveform='rect', supervise=False, tau_s=0.0):
        c = self.c; N = self.N; dt = self.dt
        B = len(kappa)
        if isinstance(rng, (int, np.integer)):
            rng = np.random.default_rng(int(rng))     # common random numbers across repeated calls
        M = c['M'][None, :]; D = c['D'][None, :]
        P = c['P'][None, :] if P_override is None else P_override
        K = self.K[None, :]
        C = c['C'][None, :] if C_override is None else C_override
        src, dst = self.src, self.dst
        IncT = self.Inc  # (L,N)
        kap = np.asarray(kappa, float)[:, None]
        Aamp = np.asarray(A, float)[:, None]
        Ta = np.asarray(Ta, float)[:, None]
        tau_p = np.asarray(tau_p, float)[:, None]
        pattern = np.asarray(pattern, float)
        wmask = np.array(wmask, float, copy=True)
        if self.kind in ('Pi', 'S') and len(self.H):
            self.setup_pairwise(wmask)
        Hmem = np.array(self.H, dtype=int) if len(self.H) else np.zeros((0, 3), int)
        split_time = np.full(wmask.shape, np.inf)
        th = np.repeat(self.th0[None, :], B, 0).copy()
        om = np.zeros((B, N))
        s = np.ones((B, len(K[0])))
        q = np.zeros_like(s)
        trip_t = np.full(s.shape, np.inf)
        Fmax_ratio = np.zeros(B); ommax = np.zeros(B); rocof = np.zeros(B)
        first_trip = np.full(B, np.inf)
        rec = {} if record is None else {k: [] for k in record}
        rec_t = []
        nsteps = int(round(T / dt))

        def attack(t):
            if waveform == 'rect':
                g = ((t >= t0) & (t < t0 + Ta)).astype(float)
            elif waveform == 'ramp':      # ramp-up attack of duration Ta
                g = np.clip((t - t0) / np.maximum(Ta, 1e-9), 0, 1) * (t >= t0) * (t < t0 + 2 * Ta)
            elif waveform == 'sine':      # oscillatory attack, period Ta, active for 5 s
                g = np.sin(2 * np.pi * (t - t0) / np.maximum(Ta, 1e-9)) * ((t >= t0) & (t < t0 + 5.0))
            elif waveform == 'square':    # switching attack of period Ta, active for 10 s
                g = np.sign(np.sin(2 * np.pi * (t - t0) / Ta)) * ((t >= t0) & (t < t0 + 10.0))
            return Aamp * g * pattern

        Gd = (c.get('c_d', 0.0) * self.K)[None, :]   # stiffness-proportional (Rayleigh) line damping

        def rhs(th, om, t):
            Dl = th[:, src] - th[:, dst]
            F = s * K * np.sin(Dl)
            Fd = s * Gd * (om[:, src] - om[:, dst])
            acc = P - D * om - (F + Fd) @ IncT + attack(t)
            if kap.any() and len(self.H):
                if self.kind == 'H':
                    phi = 2 * th[:, self.ap[:, 1]] - th[:, self.ap[:, 2]] - th[:, self.ap[:, 3]]
                    term = wmask[:, self.ap[:, 0]] * (np.sin(phi) - self.sinphi0[None, :])
                    acc = acc - kap * (term @ self.ApexInc)
                elif self.kind in ('Pi', 'S'):
                    d = th[:, self.pI] - th[:, self.pJ]
                    term = self.Wb * (np.sin(d) - self.sind0[None, :])
                    acc = acc - kap * (term @ self.PairInc)
            return om, acc / M

        t = 0.0
        for n in range(nsteps):
            tm = (n + 0.5) * dt          # zero-order-hold input: attack held constant on [n dt, (n+1) dt)
            k1t, k1o = rhs(th, om, tm)
            k2t, k2o = rhs(th + 0.5 * dt * k1t, om + 0.5 * dt * k1o, tm)
            k3t, k3o = rhs(th + 0.5 * dt * k2t, om + 0.5 * dt * k2o, tm)
            k4t, k4o = rhs(th + dt * k3t, om + dt * k3o, tm)
            th = th + dt / 6 * (k1t + 2 * k2t + 2 * k3t + k4t)
            om = om + dt / 6 * (k1o + 2 * k2o + 2 * k3o + k4o)
            if noise is not None:
                om = om + noise * np.sqrt(dt) * rng.standard_normal(om.shape) / M
            t = (n + 1) * dt
            Dl = th[:, src] - th[:, dst]
            F = s * K * np.sin(Dl)
            ov = (np.abs(F) >= C) & (s > 0)
            q = np.where(ov, q + dt, q * np.exp(-dt / tau_r))
            Fmax_ratio = np.maximum(Fmax_ratio, np.max(np.abs(F) / C, axis=1))
            omc = om - (om * c['M']).sum(1, keepdims=True) / c['M'].sum()
            ommax = np.maximum(ommax, np.max(np.abs(om), axis=1))
            rocof = np.maximum(rocof, np.max(np.abs(k4o), axis=1))
            trip = (q >= tau_p) & (q > 0) & (s > 0)
            if trip.any():
                s = np.where(trip, 0.0, s)
                trip_t = np.where(trip, t, trip_t)
                first_trip = np.minimum(first_trip, np.where(trip.any(1), t, np.inf))
                if supervise and len(self.H):
                    from scipy.sparse import coo_matrix
                    from scipy.sparse.csgraph import connected_components
                    for b in np.where(trip.any(1))[0]:
                        al = s[b] > 0
                        G = coo_matrix((np.ones(al.sum()), (src[al], dst[al])), shape=(N, N))
                        _, lab = connected_components(G, directed=False)
                        split = ~((lab[Hmem[:, 0]] == lab[Hmem[:, 1]]) & (lab[Hmem[:, 0]] == lab[Hmem[:, 2]]))
                        newly = split & ~np.isfinite(split_time[b])
                        split_time[b, newly] = t
            if supervise and len(self.H):
                dis = (t >= split_time + tau_s) & (wmask > 0)
                if dis.any():
                    wmask[dis] = 0.0
                    if self.kind in ('Pi', 'S'):
                        for b in np.where(dis.any(1))[0]:
                            self.Wb[b] = wmask[b] @ self.Mmap
            if record is not None and (n % 10 == 0):
                rec_t.append(t)
                if 'theta' in rec: rec['theta'].append(th.copy())
                if 'omega' in rec: rec['omega'].append(om.copy())
                if 'F' in rec: rec['F'].append(F.copy())
                if 's' in rec: rec['s'].append(s.copy())
            if stop_on_first_trip and np.isfinite(first_trip).all():
                break
        out = dict(trip_t=trip_t, first_trip=first_trip, Fmax_ratio=Fmax_ratio, ommax=ommax,
                   rocof=rocof, s=s, th=th, om=om)
        out['ntrip'] = np.isfinite(trip_t).sum(1)
        out['LL'] = np.array([lost_load(c, s[b] > 0) for b in range(B)])
        out['nisl'] = np.array([n_islands(c, s[b] > 0) for b in range(B)])
        out['split_time'] = split_time
        if record is not None:
            out['rec_t'] = np.array(rec_t)
            for k in rec: out[k] = np.array(rec[k])
        return out


def lost_load(c, alive):
    """Static island balancing: served load in island I = min(G_I, L_I)."""
    G = nx.Graph(); G.add_nodes_from(range(c['N']))
    G.add_edges_from([(a, b) for a, b, al in zip(c['src'], c['dst'], alive) if al])
    Pg, Pd = c['Pg'], c['Pd']
    served = 0.0
    for comp in nx.connected_components(G):
        comp = list(comp)
        served += min(Pg[comp].sum(), Pd[comp].sum())
    return 1.0 - served / Pd.sum()


def n_islands(c, alive):
    G = nx.Graph(); G.add_nodes_from(range(c['N']))
    G.add_edges_from([(a, b) for a, b, al in zip(c['src'], c['dst'], alive) if al])
    return nx.number_connected_components(G)


# ----------------------------------------------------------------------------- control clusters
def eff_resistance(c):
    L = c['Inc'].T @ np.diag(c['K']) @ c['Inc']; Lp = np.linalg.pinv(L)
    d = np.diag(Lp); return d[:, None] + d[None, :] - 2 * Lp


def perfect_matchings(nodes):
    if not nodes:
        yield []
        return
    a = nodes[0]
    for i in range(1, len(nodes)):
        b = nodes[i]
        rest = nodes[1:i] + nodes[i + 1:]
        for m in perfect_matchings(rest):
            yield [(a, b)] + m


def control_clusters(c, size=6, hop=4, exclude_radial_gen=True, max_clusters=None):
    G = nx.Graph(); G.add_nodes_from(range(c['N'])); G.add_edges_from(zip(c['src'], c['dst']))
    R = eff_resistance(c)
    deg = np.array([G.degree(i) for i in range(c['N'])])
    avail = set(i for i in range(c['N']) if not (exclude_radial_gen and c['isgen'][i] and deg[i] == 1))
    clusters = []
    tried = set()
    while len(avail) >= size:
        cands = [i for i in avail if i not in tried]
        if not cands: break
        seed = max(cands, key=lambda i: (deg[i], -i)); tried.add(seed)
        cl = [seed] + sorted(avail - {seed}, key=lambda j: R[seed, j])[:size - 1]
        sp = dict(nx.single_source_shortest_path_length(G, seed))
        if max(sp.get(j, 99) for j in cl) > hop:
            continue
        # Pasch labelling: antipodal pairs (0,5),(1,4),(2,3) = matching maximising effective resistance
        best = max(perfect_matchings(list(cl)), key=lambda m: sum(R[a, b] for a, b in m))
        lab = [best[0][0], best[1][0], best[2][0], best[2][1], best[1][1], best[0][1]]
        clusters.append(lab); avail -= set(cl)
        if max_clusters and len(clusters) >= max_clusters: break
    return clusters
