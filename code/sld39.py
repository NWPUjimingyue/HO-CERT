"""Engineering single-line diagram (SLD) of the IEEE 39-bus New England system.

Bus bars, generators with step-up transformers, loads, breakers and line routing follow the
layout of the classical one-line diagram.  All drawing is in data units of a 24 x 16 canvas.
"""
import numpy as np
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch, Polygon
from matplotlib.lines import Line2D
from hgdraw import INK, INK2, MUTED, GROUP_COLS, TRIP, lighten

# bus label -> (x, y, orientation, half-length of the bus bar)
BUS = {
    1: (1.0, 10.0, 'v', 0.45), 2: (3.0, 13.0, 'h', 0.55), 3: (4.8, 10.6, 'h', 0.5), 4: (4.8, 8.2, 'h', 0.5),
    5: (3.8, 6.3, 'h', 0.4), 6: (5.6, 5.0, 'h', 0.5), 7: (3.4, 4.4, 'h', 0.35), 8: (3.0, 3.0, 'h', 0.45),
    9: (2.6, 1.6, 'h', 0.35), 10: (10.2, 4.4, 'h', 0.45), 11: (8.0, 4.4, 'h', 0.4), 12: (8.0, 6.4, 'h', 0.4),
    13: (10.2, 6.4, 'h', 0.45), 14: (7.8, 8.2, 'h', 0.5), 15: (10.4, 8.2, 'h', 0.45), 16: (13.2, 8.2, 'h', 0.7),
    17: (12.0, 10.6, 'h', 0.5), 18: (8.5, 10.6, 'h', 0.45), 19: (13.2, 5.6, 'h', 0.45), 20: (13.2, 3.8, 'h', 0.4),
    21: (16.5, 7.0, 'h', 0.45), 22: (20.0, 7.0, 'h', 0.5), 23: (20.0, 9.6, 'h', 0.5), 24: (16.5, 9.6, 'h', 0.45),
    25: (9.0, 13.0, 'h', 0.55), 26: (14.2, 13.0, 'h', 0.7), 27: (14.2, 11.7, 'h', 0.45), 28: (18.0, 14.2, 'h', 0.45),
    29: (21.0, 13.0, 'h', 0.5), 39: (1.0, 1.6, 'v', 0.5),
}
# generator terminal bus -> (network bus, position of the generator symbol, name)
GEN = {30: (2, (3.0, 15.15), 'G10'), 37: (25, (9.0, 15.15), 'G8'), 38: (29, (21.0, 15.15), 'G9'),
       31: (6, (5.6, 2.75), 'G2'), 32: (10, (10.2, 2.15), 'G3'), 33: (19, (15.45, 5.6), 'G4'),
       34: (20, (13.2, 1.55), 'G5'), 35: (22, (22.25, 7.0), 'G6'), 36: (23, (22.25, 9.6), 'G7')}
G1 = ((-0.55, 1.6), 'G1')      # generator directly at bus 39 (equivalent of the external system)
XFMR = {(11, 12), (12, 13), (19, 20)}   # in-network transformers


def _bar_ends(b):
    x, y, o, hl = BUS[b]
    return ((x - hl, y), (x + hl, y)) if o == 'h' else ((x, y - hl), (x, y + hl))


def _attach(b, other):
    """Attachment point on bar b towards point `other`, and the end of the short stub leaving the bar."""
    x, y, o, hl = BUS[b]
    ox, oy = other
    if o == 'h':
        if abs(oy - y) > 0.15:
            px = float(np.clip(ox, x - 0.8 * hl, x + 0.8 * hl)); s_ = 0.32 * np.sign(oy - y)
            return (px, y), (px, y + s_)
        px = x + hl if ox > x else x - hl
        return (px, y), (px + (0.25 if ox > x else -0.25), y)
    if abs(ox - x) > 0.15:
        py = float(np.clip(oy, y - 0.8 * hl, y + 0.8 * hl)); s_ = 0.32 * np.sign(ox - x)
        return (x, py), (x + s_, py)
    py = y + hl if oy > y else y - hl
    return (x, py), (x, py + (0.25 if oy > y else -0.25))


def _route(pa, qa, qb, pb):
    """Orthogonal routing between the stub ends qa and qb (horizontal and vertical segments only)."""
    pa, qa, qb, pb = map(np.asarray, (pa, qa, qb, pb))
    va = abs(qa[1] - pa[1]) > 1e-9; vb = abs(qb[1] - pb[1]) > 1e-9
    if abs(qa[0] - qb[0]) < 1e-9 or abs(qa[1] - qb[1]) < 1e-9:
        mid = [qa, qb]
    elif va and vb:
        ym = 0.5 * (qa[1] + qb[1]); mid = [qa, (qa[0], ym), (qb[0], ym), qb]
    elif (not va) and (not vb):
        xm = 0.5 * (qa[0] + qb[0]); mid = [qa, (xm, qa[1]), (xm, qb[1]), qb]
    elif va:
        mid = [qa, (qa[0], qb[1]), qb]
    else:
        mid = [qa, (qb[0], qa[1]), qb]
    return np.array([pa] + [np.asarray(m, float) for m in mid] + [pb])


def _path_mid(P):
    """Point halfway along a polyline and the unit direction there."""
    seg = np.diff(P, axis=0); Ls = np.linalg.norm(seg, axis=1); s = 0.5 * Ls.sum(); acc = 0.0
    for k, Lk in enumerate(Ls):
        if acc + Lk >= s and Lk > 0:
            u = seg[k] / Lk; return P[k] + (s - acc) * u, u
        acc += Lk
    return P[-1], np.array([1.0, 0.0])


def _clear(pt, segs):
    """Smallest distance from a point to a set of segments."""
    p = np.array(pt); best = 1e9
    for a, b in segs:
        a, b = np.array(a), np.array(b); d = b - a; L2 = d @ d
        t = 0.0 if L2 == 0 else np.clip((p - a) @ d / L2, 0, 1)
        best = min(best, np.linalg.norm(p - (a + t * d)))
    return best


def _xfmr(ax, p, q, z, col=INK, r=0.17):
    """Two-winding transformer symbol centred on segment p-q."""
    p, q = np.array(p), np.array(q); d = q - p; L = np.linalg.norm(d); u = d / L; m = (p + q) / 2
    c1, c2 = m - 0.55 * r * u, m + 0.55 * r * u
    ax.plot(*np.c_[p, c1 - r * u], color=col, lw=0.6, zorder=z); ax.plot(*np.c_[c2 + r * u, q], color=col, lw=0.6, zorder=z)
    for cc in (c1, c2): ax.add_patch(Circle(cc, r, fc='white', ec=col, lw=0.55, zorder=z + 0.1))


def _gen(ax, pos, name, z, col=INK, r=0.34, fs=4.6, name_side='auto'):
    ax.add_patch(Circle(pos, r, fc='white', ec=col, lw=0.65, zorder=z + 0.2))
    t = np.linspace(-1, 1, 40); ax.plot(pos[0] + 0.62 * r * t, pos[1] + 0.32 * r * np.sin(np.pi * t), color=col, lw=0.55, zorder=z + 0.3)
    if name:
        dx, dy = (0, r + 0.32) if name_side == 'top' else ((r + 0.15, 0) if name_side == 'right' else ((0, -r - 0.3) if name_side == 'bottom' else (-r - 0.15, 0)))
        ha = 'center' if dx == 0 else ('left' if dx > 0 else 'right')
        ax.text(pos[0] + dx, pos[1] + dy, name, fontsize=fs, ha=ha, va='center', color=INK2, zorder=z + 0.3)


def _breaker(ax, pt, closed, z, s=0.13, col=INK):
    ax.add_patch(Rectangle((pt[0] - s / 2, pt[1] - s / 2), s, s, fc=col if closed else 'white', ec=col, lw=0.4, zorder=z + 0.4))


def draw_sld(ax, c, line_col=None, line_lw=None, tripped=None, bus_col=None, bus_lw=2.0, groups=None, triads=None,
             loads=True, load_col=None, load_size=None, flow=None, labels=True, label_fs=4.4, breakers=True,
             highlight_bus=None, highlight_lines=(), gens=True, z=2, lw_default=0.8, line_default='#8c8b87',
             gen_names=True, tripped_col=None, gc=None, trip_cross=True, group_cols=None):
    """Draw the SLD.  Arrays indexed by the line index of c / bus index of c.
    groups: list of bus-index lists (colours the bus bars); triads: list of bus-index triples (dotted links)."""
    lab = list(map(int, c['labels'])); idx = {b: i for i, b in enumerate(lab)}
    L = len(c['K']); src, dst = c['src'], c['dst']
    GROUP_COLS = globals()['GROUP_COLS'] if group_cols is None else group_cols
    gid = {}
    if groups is not None:
        for g, m in enumerate(groups):
            for i in m: gid[lab[i]] = g
    # ---- communication links of the triads (cyber layer), drawn below everything
    if triads is not None:
        for t in triads:
            bs = [lab[i] for i in t]; g = gid.get(bs[0], 0)
            P = np.array([BUS[b][:2] for b in bs])
            ax.add_patch(Polygon(P, closed=True, fc='none', ec=lighten(GROUP_COLS[g], 0.75), lw=0.4,
                                 ls=(0, (1.0, 1.4)), alpha=1.0, zorder=z - 1))
    # ---- group controllers (cyber layer): star links from a GC marker to the member buses
    if gc is not None and groups is not None:
        for g, m in enumerate(groups):
            gx, gy = gc[g]
            for i in m:
                bx, by = BUS[lab[i]][:2]
                ax.plot([gx, bx], [gy, by], color=lighten(GROUP_COLS[g], 0.7), lw=0.45, ls=(0, (1.0, 1.3)), zorder=z - 1)
            ax.add_patch(Rectangle((gx - 0.55, gy - 0.3), 1.1, 0.6, fc='white', ec=GROUP_COLS[g], lw=0.7, zorder=z + 2))
            ax.text(gx, gy, f'GC$_{g + 1}$', fontsize=4.6, ha='center', va='center', color=GROUP_COLS[g], zorder=z + 2.1)
    segs = []
    # ---- lines
    for l in range(L):
        a, b = lab[src[l]], lab[dst[l]]
        if a in GEN or b in GEN:
            continue  # generator step-ups drawn with the generators
        pa, qa = _attach(a, BUS[b][:2]); pb, qb = _attach(b, BUS[a][:2])
        RP = _route(pa, qa, qb, pb); segs += [(RP[k], RP[k + 1]) for k in range(len(RP) - 1)]
        mmid, umid = _path_mid(RP[1:-1])
        col = line_default if line_col is None else line_col[l]
        w = lw_default if line_lw is None else line_lw[l]
        tr = tripped is not None and tripped[l]
        if tr:
            tc = TRIP if tripped_col is None else tripped_col[l]
            ax.plot(*RP.T, color=tc, lw=1.3, ls=(0, (2.4, 1.2)), zorder=z + 0.1, solid_capstyle='butt')
            if trip_cross:
                m = mmid
                ax.plot([m[0] - 0.16, m[0] + 0.16], [m[1] - 0.16, m[1] + 0.16], color=tc, lw=0.9, zorder=z + 0.5)
                ax.plot([m[0] - 0.16, m[0] + 0.16], [m[1] + 0.16, m[1] - 0.16], color=tc, lw=0.9, zorder=z + 0.5)
        else:
            ax.plot(*RP.T, color=col, lw=w, zorder=z, solid_capstyle='butt', solid_joinstyle='miter')
        if (a, b) in XFMR or (b, a) in XFMR:
            _xfmr(ax, qa, qb, z + 0.2, col=INK2)
        if breakers:
            bc = INK2 if not tr else (TRIP if tripped_col is None else tripped_col[l])
            _breaker(ax, qa, not tr, z, col=bc); _breaker(ax, qb, not tr, z, col=bc)
        if flow is not None and not tr and abs(flow[l]) > 1e-6:
            m = mmid; u = umid if flow[l] > 0 else -umid
            ax.add_patch(FancyArrowPatch(m - 0.18 * u, m + 0.18 * u, arrowstyle='-|>', mutation_scale=4.2, color=INK2, lw=0.4, zorder=z + 0.6))
        if l in highlight_lines:
            mm = mmid
            ax.plot(*mm, marker=highlight_lines[l] if isinstance(highlight_lines, dict) else 'D', ms=5, mfc='white', mec=INK, mew=0.7, zorder=z + 1)
    # ---- generators with step-up transformers
    if gens:
        for gb, (nb, gp, name) in GEN.items():
            l = [k for k in range(L) if {lab[src[k]], lab[dst[k]]} == {gb, nb}][0]
            x, y, o, hl = BUS[nb]
            p = (gp[0], y) if abs(gp[0] - x) < 1e-6 else (x + np.sign(gp[0] - x) * hl, y)
            if abs(gp[0] - x) < 1e-6:
                q = (gp[0], gp[1] - np.sign(gp[1] - y) * 0.34)
            else:
                q = (gp[0] - np.sign(gp[0] - x) * 0.34, gp[1])
            tr = tripped is not None and tripped[l]
            _xfmr(ax, p, q, z, col=TRIP if tr else INK2)
            side = 'top' if gp[1] > y + 0.5 else ('bottom' if gp[1] < y - 0.5 else 'right')
            _gen(ax, gp, name if gen_names else None, z, name_side=side)
        _gen(ax, G1[0], G1[1] if gen_names else None, z, name_side='bottom')
        ax.plot([G1[0][0] + 0.34, BUS[39][0]], [G1[0][1]] * 2, color=INK2, lw=0.6, zorder=z)
    # ---- loads
    if loads:
        for i in c['load_buses']:
            b = lab[i]; x, y, o, hl = BUS[b]
            if o == 'h':
                base = (x + 0.45 * hl, y); tip = (x + 0.45 * hl, y - 0.55)
            else:
                base = (x, y - 0.45 * hl); tip = (x - 0.55, y - 0.45 * hl)
            col = INK2 if load_col is None else load_col[i]
            ax.add_patch(FancyArrowPatch(base, tip, arrowstyle='-|>', mutation_scale=5.5, color=INK2, lw=0.55, zorder=z + 0.3))
            if load_size is not None:
                ctr = (tip[0], tip[1] - load_size[i] + 0.05) if o == 'h' else (tip[0] - load_size[i] + 0.05, tip[1])
                ax.add_patch(Circle(ctr, load_size[i], fc=col, ec=INK, lw=0.4, zorder=z + 1.2))
    # ---- bus bars
    for b, (x, y, o, hl) in BUS.items():
        i = idx[b]
        col = INK if bus_col is None else bus_col[i]
        if groups is not None and b in gid: col = GROUP_COLS[gid[b]]
        e1, e2 = _bar_ends(b)
        ax.plot([e1[0], e2[0]], [e1[1], e2[1]], color=col, lw=bus_lw, solid_capstyle='butt', zorder=z + 1)
        if labels is True or (labels and b in labels):
            if o == 'h':
                cands = [((x - hl - 0.06, y + 0.06), 'right', 'bottom', (x - hl - 0.3, y + 0.25)), ((x + hl + 0.06, y + 0.06), 'left', 'bottom', (x + hl + 0.3, y + 0.25)),
                         ((x - hl - 0.06, y - 0.06), 'right', 'top', (x - hl - 0.3, y - 0.25)), ((x + hl + 0.06, y - 0.06), 'left', 'top', (x + hl + 0.3, y - 0.25)),
                         ((x - 0.2, y + 0.12), 'right', 'bottom', (x - 0.4, y + 0.32))]
            else:
                cands = [((x + 0.12, y + hl + 0.05), 'left', 'bottom', (x + 0.3, y + hl + 0.25)), ((x - 0.12, y + hl + 0.05), 'right', 'bottom', (x - 0.3, y + hl + 0.25))]
            best = max(cands, key=lambda cd: _clear(cd[3], segs))
            ax.text(*best[0], str(b), fontsize=label_fs, ha=best[1], va=best[2], color=INK, zorder=z + 1.5)
    if highlight_bus is not None:
        for hb in np.atleast_1d(highlight_bus):
            b = lab[int(hb)]; x, y, o, hl = BUS[b]
            ax.add_patch(Rectangle((x - hl - 0.22, y - 0.3), 2 * hl + 0.44, 0.6, fc='none', ec=INK, lw=0.8, zorder=z + 2,
                                   ls='-') if o == 'h' else Rectangle((x - 0.3, y - hl - 0.22), 0.6, 2 * hl + 0.44, fc='none', ec=INK, lw=0.8, zorder=z + 2))
    ax.set_xlim(-1.4, 23.2); ax.set_ylim(0.0, 16.0); ax.set_aspect('equal'); ax.set_axis_off()


def line_midpoint(c, l):
    lab = list(map(int, c['labels'])); a, b = lab[c['src'][l]], lab[c['dst'][l]]
    if a in GEN or b in GEN: return None
    pa, qa = _attach(a, BUS[b][:2]); pb, qb = _attach(b, BUS[a][:2])
    return _path_mid(_route(pa, qa, qb, pb)[1:-1])[0]


def legend_symbols(ax, x, y, fs=5.2, dy=0.9, items=('bus', 'gen', 'xfmr', 'load', 'breaker', 'trip')):
    """Small symbol legend in data coordinates."""
    k = 0
    for it in items:
        yy = y - k * dy
        if it == 'bus': ax.plot([x - 0.3, x + 0.3], [yy, yy], color=INK, lw=2.0, solid_capstyle='butt'); t = 'bus bar'
        elif it == 'gen': _gen(ax, (x, yy), None, 5, r=0.26); t = 'generator'
        elif it == 'xfmr': _xfmr(ax, (x - 0.4, yy), (x + 0.4, yy), 5, col=INK2, r=0.13); t = 'transformer'
        elif it == 'load': ax.add_patch(FancyArrowPatch((x, yy + 0.25), (x, yy - 0.3), arrowstyle='-|>', mutation_scale=4.5, color=INK2, lw=0.5)); t = 'load'
        elif it == 'breaker': _breaker(ax, (x - 0.12, yy), True, 5, col=INK2); _breaker(ax, (x + 0.12, yy), False, 5, col=TRIP); t = 'breaker closed / open'
        elif it == 'trip':
            ax.plot([x - 0.4, x + 0.4], [yy, yy], color=TRIP, lw=0.8, ls=(0, (2.2, 1.4))); t = 'tripped line'
        ax.text(x + 0.6, yy, t, fontsize=fs, va='center', color=INK2); k += 1
