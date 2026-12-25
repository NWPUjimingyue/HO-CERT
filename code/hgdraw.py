"""Drawing helpers for higher-order (hypergraph) network figures."""
import numpy as np, networkx as nx
from scipy.spatial import ConvexHull
from matplotlib.patches import Polygon, PathPatch, FancyBboxPatch
from matplotlib.path import Path
import matplotlib.colors as mcolors

# coordination-group colours: the three phase colours and dark grey, repeated for larger systems
GROUP_COLS = ['#1F4E8C', '#A87400', '#B2182B', '#404040'] * 5
TRIP = '#B2182B'      # tripped lines and open breakers
INK, INK2, MUTED, GRID = '#000000', '#404040', '#808080', '#d0d0d0'
_POS = {}


def graph(c):
    G = nx.Graph(); G.add_nodes_from(range(c['N'])); G.add_edges_from(zip(c['src'], c['dst']))
    return G


def layout(c, key=None, seed=3, H=None, w_h=1.0):
    """Cached Kamada-Kawai layout of the grid, optionally augmented with the pair edges of the triads
    (so that coordination groups are drawn compactly), normalised to the unit box."""
    key = key or c.get('name', 'g') + str(c['N']) + ('H' if H is not None else '')
    if key not in _POS:
        G = graph(c)
        if H is not None:
            for t in H:
                t = list(t[:3])
                for a in range(3):
                    for b in range(a + 1, 3):
                        if not G.has_edge(t[a], t[b]): G.add_edge(t[a], t[b], weight=w_h)
            for u, v in G.edges(): G[u][v].setdefault('weight', 1.0)
            p = nx.kamada_kawai_layout(G, weight='weight')
        else:
            p = nx.kamada_kawai_layout(G)
        P = np.array([p[i] for i in range(c['N'])]); P -= P.min(0); P /= P.max(0).max()
        _POS[key] = P
    return _POS[key]


def lighten(col, f=0.5):
    r, g, b = mcolors.to_rgb(col); return (1 - f * (1 - r), 1 - f * (1 - g), 1 - f * (1 - b))


def bubble(ax, pts, color, pad=0.035, alpha=0.18, lw=0.8, z=0, n=24, ls='-', ealpha=None):
    """Rounded convex hull ('bubble') around a set of 2-D points, the usual rendering of a hyperedge."""
    pts = np.atleast_2d(pts)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.concatenate([p + pad * np.c_[np.cos(th), np.sin(th)] for p in pts])
    hull = ring[ConvexHull(ring).vertices]
    ax.add_patch(Polygon(hull, closed=True, facecolor=mcolors.to_rgba(color, alpha), edgecolor=mcolors.to_rgba(color, min(1, alpha + 0.55) if ealpha is None else ealpha),
                         lw=lw, zorder=z, ls=ls, joinstyle='round'))


def triangle(ax, pts, color, alpha=0.25, lw=0.6, z=0):
    ax.add_patch(Polygon(np.atleast_2d(pts), closed=True, facecolor=mcolors.to_rgba(color, alpha),
                         edgecolor=mcolors.to_rgba(color, min(1, alpha + 0.5)), lw=lw, zorder=z, joinstyle='round'))


def draw_grid(ax, c, pos, line_col=None, line_w=None, node_col=None, node_size=None, gen_marker='s', z=2,
              base_col='#bdbcb7', base_w=0.6, edge_col=INK2, node_lw=0.4, skip_lines=()):
    """Physical grid: lines (optionally coloured per line) and buses (generators as squares)."""
    L = len(c['src'])
    for l, (a, b) in enumerate(zip(c['src'], c['dst'])):
        if l in skip_lines: continue
        col = base_col if line_col is None or line_col[l] is None else line_col[l]
        w = base_w if line_w is None else line_w[l]
        ax.plot(*pos[[a, b]].T, color=col, lw=w, zorder=z, solid_capstyle='round')
    for i in range(c['N']):
        col = 'white' if node_col is None or node_col[i] is None else node_col[i]
        s = (9 if c['N'] > 60 else 16) if node_size is None else node_size[i]
        ax.scatter(*pos[i], s=s, marker=gen_marker if c['isgen'][i] else 'o', facecolor=col, edgecolor=edge_col,
                   lw=node_lw, zorder=z + 1)


def draw_triads(ax, pos, H, groups=None, mode='triangle', alpha=0.22, pad=0.03, z=1, cols=GROUP_COLS):
    """Hyperedges (triads) as filled triangles or bubbles; colour by control group."""
    gid = {}
    if groups is not None:
        for g, members in enumerate(groups):
            for i in members: gid[i] = g
    for h in H:
        tri = list(h[:3]) if not isinstance(h, dict) else list(h['nodes'])
        col = cols[gid.get(tri[0], 0) % len(cols)]
        if mode == 'triangle':
            triangle(ax, pos[tri], col, alpha=alpha, z=z)
        else:
            bubble(ax, pos[tri], col, pad=pad, alpha=alpha, z=z)


def oblique(P, z=0.0, sx=1.0, sy=0.42, shear=0.38):
    """Map planar coordinates to an oblique 'layer' (pseudo-3-D multilayer drawing)."""
    P = np.atleast_2d(P)
    return np.c_[sx * P[:, 0] + shear * P[:, 1], sy * P[:, 1] + z]


def layer_plane(ax, z, color='#eef3fa', edge='#c4d6ee', xr=(-0.08, 1.08), yr=(-0.1, 1.1), label=None, sx=1.0, sy=0.42, shear=0.38,
                fs=7, zorder=0):
    corners = np.array([[xr[0], yr[0]], [xr[1], yr[0]], [xr[1], yr[1]], [xr[0], yr[1]]])
    Q = oblique(corners, z, sx, sy, shear)
    ax.add_patch(Polygon(Q, closed=True, facecolor=color, edgecolor=edge, lw=0.7, zorder=zorder))
    if label:
        ax.text(Q[0, 0] + 0.02, Q[0, 1] + 0.015, label, fontsize=fs, style='italic', color=INK2, zorder=zorder + 1, va='bottom')
    return Q


def header(ax, x, y, w, h, text, fc='#1f3f73', tc='white', fs=7.2, z=10):
    """Navy title bar for schematic panels."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.012', fc=fc, ec=fc, lw=0.5, zorder=z,
                                transform=ax.transAxes, clip_on=False))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', color=tc, fontsize=fs, fontweight='bold', transform=ax.transAxes,
            zorder=z + 1)


def framebox(ax, x, y, w, h, ec='#1f3f73', fc='none', lw=0.8, z=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.015', fc=fc, ec=ec, lw=lw, zorder=z,
                                transform=ax.transAxes, clip_on=False))


def chord(ax, th1, th2, r=1.0, color='k', lw=0.6, alpha=0.6, z=1):
    """Quadratic Bezier chord between two angles on a circle of radius r."""
    p1 = r * np.array([np.cos(th1), np.sin(th1)]); p2 = r * np.array([np.cos(th2), np.sin(th2)])
    path = Path([p1, (0, 0), p2], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    ax.add_patch(PathPatch(path, fc='none', ec=mcolors.to_rgba(color, alpha), lw=lw, zorder=z, capstyle='round'))


def sankey(ax, stages, labels, colors, stage_names, x0=0.0, dx=1.0, width=0.08, gap=0.025, alpha=0.45, fs=6.0, show_counts=True,
           label_side='left'):
    """Alluvial diagram. stages: list of integer class arrays (one per stage, same length = number of items)."""
    n = len(stages[0]); K = len(labels)
    tops = []
    for s, cls in enumerate(stages):
        cnt = np.array([np.sum(cls == k) for k in range(K)]) / n
        y = 1.0; ys = {}
        for k in range(K):
            ys[k] = (y, y - cnt[k]); y -= cnt[k] + gap * (cnt[k] > 0)
        tops.append(ys)
        x = x0 + s * dx
        for k in range(K):
            t, b = ys[k]
            if t - b <= 0: continue
            ax.add_patch(FancyBboxPatch((x - width / 2, b), width, t - b, boxstyle='square,pad=0', fc=colors[k], ec='white', lw=0.5, zorder=3))
            if show_counts and t - b > 0.06:
                ax.text(x, (t + b) / 2, f'{int(round((t - b) * n))}', ha='center', va='center', fontsize=fs - 0.6, color='white', zorder=4,
                        fontweight='bold')
        ax.text(x, -0.07 - gap, stage_names[s], ha='center', va='top', fontsize=fs)
    for s in range(len(stages) - 1):
        a, b = stages[s], stages[s + 1]
        outc = {k: tops[s][k][0] for k in range(K)}; inc = {k: tops[s + 1][k][0] for k in range(K)}
        xa = x0 + s * dx + width / 2; xb = x0 + (s + 1) * dx - width / 2
        for k1 in range(K):
            for k2 in range(K):
                m = np.sum((a == k1) & (b == k2)) / n
                if m <= 0: continue
                y1t, y2t = outc[k1], inc[k2]; y1b, y2b = y1t - m, y2t - m
                outc[k1] = y1b; inc[k2] = y2b
                xs = np.linspace(xa, xb, 30); sm = (1 - np.cos(np.pi * (xs - xa) / (xb - xa))) / 2
                top = y1t + (y2t - y1t) * sm; bot = y1b + (y2b - y1b) * sm
                ax.fill_between(xs, bot, top, color=colors[k1], alpha=alpha, lw=0, zorder=1)
    if label_side:
        s0 = 0 if label_side == 'left' else len(stages) - 1; xl = x0 + s0 * dx + (-1 if label_side == 'left' else 1) * (width / 2 + 0.03)
        for k in range(K):
            t, b = tops[s0][k]
            if t - b > 0:
                ax.text(xl, (t + b) / 2, labels[k], ha='right' if label_side == 'left' else 'left', va='center', fontsize=fs, color=INK)
    ax.set_xlim(x0 - 0.55, x0 + (len(stages) - 1) * dx + 0.2); ax.set_ylim(-0.2, 1.03); ax.set_axis_off()


# ---------------------------------------------------------------- engineering glyphs for graph layouts
from matplotlib.path import Path as _Path
BUSBAR = _Path([(-1.6, -0.32), (1.6, -0.32), (1.6, 0.32), (-1.6, 0.32), (-1.6, -0.32)], closed=True)


def eng_nodes(ax, c, pos, bus_col=None, s_bus=10, s_gen=16, z=4, gen_col=INK2, skip=()):
    """Buses as short bus bars, generators as a circle with a sine glyph (engineering one-line style)."""
    for i in range(c['N']):
        if i in skip: continue
        col = INK if bus_col is None or bus_col[i] is None else bus_col[i]
        if c['isgen'][i]:
            ax.scatter(*pos[i], s=s_gen, marker='o', fc='white', ec=gen_col, lw=0.45, zorder=z + 0.1)
            ax.scatter(*pos[i], s=s_gen * 0.42, marker='$\\sim$', c=gen_col, lw=0, zorder=z + 0.2)
        else:
            ax.scatter(*pos[i], s=s_bus, marker=BUSBAR, c=col, lw=0, zorder=z)


def principal(pos):
    """Rotate a 2-D layout onto its principal axes (long side horizontal) and scale it into [0, 1]."""
    P0 = pos - pos.mean(0)
    _, _, Vt = np.linalg.svd(P0, full_matrices=False)
    P = P0 @ Vt.T
    return (P - P.min(0)) / (P.max(0) - P.min(0)).max()
