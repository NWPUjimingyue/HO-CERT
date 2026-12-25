"""Fig. 1: HO-CERT framework as a compact engineering schematic (lengths in mm of the printed figure).
(a) single-line diagram of a two-area grid with control groups, group controllers and a set-point attack,
(b) closed-loop hybrid model as a block diagram, (c) control group as a simplicial complex with the Pasch trade and
the surrogate ladder, (d) timing of a cascade (attack, relay timers, trips, island, supervision)."""
import os
import sys
_d = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [_d, os.path.join(_d, '..', '..')]
import numpy as np
from figstyle import *
from matplotlib.patches import Polygon, Rectangle, Circle, FancyArrowPatch
from matplotlib import colors as mcolors
from hogrid import PASCH_A, PASCH_B

W, H = 183.5, 86.0
fig = plt.figure(figsize=(DOUBLE, DOUBLE * H / W))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off(); ax.set_aspect('equal')
FS, FSS, FSL = 6.0, 5.6, 8.0
GOLD_D = C_PI   # ochre: second control group, supervision and timers
LW_BOX = 0.6
DASH = (0, (2.6, 1.4))


def box(x, y, w, h, fc='white', ec=INK, lw=LW_BOX, z=3, ls='-'):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def ortho(pts, col=INK2, lw=0.65, ms=5.0, z=6, arrow=True, ls='-'):
    P = np.asarray(pts, float)
    if len(P) > 2:
        ax.plot(*P[:-1].T, color=col, lw=lw, zorder=z, ls=ls, solid_capstyle='butt', dash_capstyle='butt')
    if arrow:
        ax.add_patch(FancyArrowPatch(P[-2], P[-1], arrowstyle='-|>', mutation_scale=ms, color=col, lw=lw, zorder=z,
                                     shrinkA=0, shrinkB=0, ls=ls))
    else:
        ax.plot(*P[-2:].T, color=col, lw=lw, zorder=z, ls=ls)


def letter(x, y, s):
    ax.text(x, y, f'({s})', fontsize=FSL, fontweight='bold', ha='left', va='bottom')


def tri(P, col, a=0.5, lw=0.55, z=3):
    ax.add_patch(Polygon(P, closed=True, fc=mcolors.to_rgba(col, a), ec=col, lw=lw, zorder=z, joinstyle='miter'))


def gen(x, y, up=True, r=1.5):
    s = 1 if up else -1
    ax.plot([x, x], [y, y + s * 2.0], color=INK, lw=0.55, zorder=4)
    ax.add_patch(Circle((x, y + s * (2.0 + r)), r, fc='white', ec=INK, lw=0.55, zorder=5))
    tt = np.linspace(-1, 1, 30)
    ax.plot(x + 0.62 * r * tt, y + s * (2.0 + r) + 0.32 * r * np.sin(np.pi * tt), color=INK, lw=0.45, zorder=6)


def load(x, y, up=False, L=3.6, col=INK, lw=0.55):
    s = 1 if up else -1
    ax.add_patch(FancyArrowPatch((x, y), (x, y + s * L), arrowstyle='-|>', mutation_scale=4.0, color=col, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=4))


def breaker(x, y, s=1.05):
    ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, fc='white', ec=INK, lw=0.45, zorder=5))


# =========================================================================== (a) single-line diagram
letter(0.5, 81.6, 'a')
XS = [10.0, 24.0, 38.0, 54.0, 68.0, 82.0]; YT, YB = 67.0, 55.0; HW = 3.6
GCOL = [C_H, GOLD_D]
grp = [0, 0, 0, 1, 1, 1]
for k, x in enumerate(XS):
    for y in (YT, YB):
        ax.plot([x - HW, x + HW], [y, y], color=GCOL[grp[k]], lw=2.4, solid_capstyle='butt', zorder=4)
for y in (YT, YB):                                          # horizontal lines (tie lines between x=38 and 54)
    for a_, b_ in zip(XS[:-1], XS[1:]):
        ax.plot([a_ + HW, b_ - HW], [y, y], color=INK2, lw=0.7, zorder=2)
        breaker(a_ + HW + 2.2, y)
for k, x in enumerate(XS):                                  # vertical lines
    xv = x + (1.8 if k % 2 == 0 else -1.8)
    ax.plot([xv, xv], [YB, YT], color=INK2, lw=0.7, zorder=2)
    breaker(xv, YB + 2.6)
for k, x in enumerate(XS):
    if k in (0, 2, 3, 5):
        gen(x - 1.2, YT, up=True)
    else:
        load(x - 1.2, YT, up=True, col=C_RED if k == 4 else INK, lw=0.85 if k == 4 else 0.55)
    load(x - 1.2, YB, up=False)
for g, (x0, x1) in enumerate([(3.4, 45.0), (47.0, 88.6)]):
    box(x0, 48.6, x1 - x0, 25.8, fc='none', ec=GCOL[g], lw=0.55, z=1, ls=(0, (3.0, 1.6)))
    ax.text((x0 + x1) / 2, 46.6, f'control group {g + 1}', fontsize=FSS, ha='center', va='center')
for g, cx in enumerate([17.0, 75.0]):
    box(cx - 5.0, 77.0, 10.0, 4.2, z=3)
    ax.text(cx, 79.1, f'GC$_{g + 1}$', fontsize=FS, ha='center', va='center', zorder=4)
    ortho([(cx, 77.0), (cx, 74.4)], col=C_H, lw=0.55, ms=4.2, ls=DASH)
box(40.5, 77.0, 11.0, 4.2, ec=C_RED, z=3)
ax.text(46.0, 79.1, 'attack', fontsize=FS, ha='center', va='center', color=INK, zorder=4)
ortho([(46.0, 77.0), (46.0, 75.8), (66.8, 75.8), (66.8, 71.0)], col=C_RED, lw=0.85, ms=4.6)
ax.text(59.0, 76.4, r'$u^{\rm a}=A\,g(t)\,\mathbf{e}$', fontsize=FSS, ha='center', va='bottom')

# =========================================================================== (b) block diagram of the hybrid model
letter(93.0, 81.6, 'b')
OX = 99.5
X = lambda v: v + OX
Y = lambda v: 47.5 + (v - 63.0) * 0.78                   # maps the drawing range 63..106 onto 47.5..81
yM = Y(86.0); SX = X(11.5)
box(X(16.5), Y(80.0), 27.5, 12.0 * 0.78); box(X(50.0), Y(81.0), 20.0, 10.0 * 0.78); box(X(50.0), Y(63.0), 20.0, 12.0 * 0.78)
box(X(16.5), Y(96.5), 27.5, 9.5 * 0.78); box(X(50.0), Y(96.5), 20.0, 9.5 * 0.78)
T = lambda x, y, s, f=FS: ax.text(X(x), Y(y), s, fontsize=f, ha='center', va='center', zorder=4)
T(30.25, 89.4, 'Swing network'); T(30.25, 85.0, r'$\mathbf{M}\dot\omega=P-\mathbf{D}\omega-\mathbf{B}F+u$', FSS); T(30.25, 81.9, r'$\dot\theta=\omega$', FSS)
T(60.0, 88.4, 'Line flows'); T(60.0, 84.0, r'$F_\ell=\sigma_\ell K_\ell\sin\Delta_\ell$', FSS)
T(60.0, 72.6, 'Overload relays'); T(60.0, 68.6, r'$\dot q_\ell=\upsilon(q_\ell,o_\ell)$', FSS); T(60.0, 65.2, r'trip at $q_\ell=\tau_{\rm p}$', FSS)
T(30.25, 103.3, 'Triadic coordination'); T(30.25, 99.1, r'$u^{\mathcal{H}}(\theta,\chi)$, gain $\kappa$', FSS)
T(60.0, 103.3, 'Supervisor'); T(60.0, 99.1, r'$\chi_h\to0$ after $\tau_{\rm s}$', FSS)
ax.add_patch(Circle((SX, yM), 2.1, fc='white', ec=INK, lw=LW_BOX, zorder=5))
ax.plot([SX - 1.1, SX + 1.1], [yM, yM], color=INK, lw=0.5, zorder=6); ax.plot([SX, SX], [yM - 1.1, yM + 1.1], color=INK, lw=0.5, zorder=6)
ortho([(X(1.2), yM), (SX - 2.1, yM)], col=C_RED, lw=0.85); ax.text(X(4.6), yM + 0.9, r'$u^{\rm a}$', fontsize=FSS, ha='center', va='bottom')
ortho([(SX + 2.1, yM), (X(16.5), yM)])
ortho([(X(44.0), yM), (X(50.0), yM)]); ax.add_patch(Circle((X(47.0), yM), 0.42, fc=INK2, ec=INK2, zorder=7))
ax.text(X(47.0), yM - 0.9, r'$\theta$', fontsize=FSS, ha='center', va='top')
ortho([(X(47.0), yM), (X(47.0), Y(94.3)), (X(37.0), Y(94.3)), (X(37.0), Y(96.5))], col=C_H)
ortho([(X(16.5), Y(100.2)), (SX, Y(100.2)), (SX, yM + 2.1)], col=C_H)
ax.text(SX - 0.9, Y(94.5), r'$u^{\mathcal{H}}$', fontsize=FSS, ha='right', va='center')
ortho([(X(60.0), Y(81.0)), (X(60.0), Y(63.0) + 12.0 * 0.78)]); ax.text(X(61.0), Y(78.0), r'$F_\ell$', fontsize=FSS, ha='left', va='center')
ortho([(X(50.0), Y(68.0)), (X(30.25), Y(68.0)), (X(30.25), Y(80.0))], col=GOLD_D, ls=DASH)
ax.text(X(40.0), Y(68.0) + 0.5, r'$\sigma$', fontsize=FSS, ha='center', va='bottom')
ortho([(X(70.0), Y(68.0)), (X(73.2), Y(68.0)), (X(73.2), Y(100.2)), (X(70.0), Y(100.2))], col=GOLD_D, ls=DASH)
ax.text(X(72.6), Y(85.0), r'$\sigma$', fontsize=FSS, ha='right', va='center')
ortho([(X(50.0), Y(100.2)), (X(44.0), Y(100.2))], col=C_H, ls=DASH); ax.text(X(47.0), Y(100.2) + 0.5, r'$\chi$', fontsize=FSS, ha='center', va='bottom')

# =========================================================================== (c) simplicial control group and ladder
letter(0.5, 38.6, 'c')
oct_pos = np.array([(0, 1.0), (-0.95, 0.15), (0.35, 0.3), (-0.35, -0.3), (0.95, -0.15), (0, -1.0)])
phys = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5), (1, 2), (3, 4)]
for cx, pat, col, nm in [(15.5, PASCH_A, C_H, r'$\mathcal{T}_{\rm A}$'), (43.5, PASCH_B, C_S, r'$\mathcal{T}_{\rm B}$')]:
    P = np.c_[cx + 9.0 * oct_pos[:, 0], 21.5 + 11.0 * oct_pos[:, 1]]
    for a_, b_ in phys:
        ax.plot(*P[[a_, b_]].T, color='#8a8a8a', lw=1.4, zorder=1, solid_capstyle='butt')
    for t in pat:
        tri(P[list(t)], col)
    for k, p in enumerate(P):
        ax.add_patch(Circle(p, 1.2, fc='white', ec=INK, lw=0.5, zorder=4))
        ax.text(*p, str(k), fontsize=4.8, ha='center', va='center', zorder=5)
    ax.text(cx, 5.8, nm, fontsize=7.0, ha='center', va='center')
ax.annotate('', xy=(32.4, 21.5), xytext=(26.6, 21.5), arrowprops=dict(arrowstyle='<|-|>', lw=0.55, color=INK2, mutation_scale=4.6))
ax.text(29.5, 23.6, r'$W^{(2)}$', fontsize=FSS, ha='center', va='center')
lad = [(r'$\mathcal{P}$', r'$\kappa=0$', C_P, 'P'), (r'$\Pi$', r'$W^{(2)}_{ij}\sin\Delta_{ij}$', C_PI, 'Pi'),
       (r'$\mathcal{S}$', r'$W^{\mathcal{S}}_{ij}\sin\Delta_{ij}$', C_S, 'S'), (r'$\mathcal{H}$', r'$\sin\varphi_{h,i}$', C_H, 'H')]
for k, (sym, form, col, key) in enumerate(lad):
    yy = 32.0 - k * 8.6
    g = np.array([[66.0, yy - 1.9], [72.0, yy - 1.9], [69.0, yy + 2.5]])
    if key == 'P':
        ax.add_patch(Polygon(g, closed=True, fc='none', ec=MUTED, lw=0.45, ls=(0, (1.2, 1.2)), zorder=3))
    elif key in ('Pi', 'S'):
        for (a_, b_), w_ in zip([(0, 1), (1, 2), (2, 0)], ([1.2, 1.2, 1.2] if key == 'Pi' else [0.55, 1.8, 1.0])):
            ax.plot(*g[[a_, b_]].T, color=col, lw=w_, zorder=3, solid_capstyle='round')
    else:
        tri(g, col, lw=0.6)
    ax.scatter(*g.T, s=3.5, c=INK, zorder=4, lw=0)
    ax.text(62.6, yy, sym, fontsize=7.0, ha='center', va='center')
    ax.text(74.5, yy, form, fontsize=FSS, ha='left', va='center')
    if k < 3:
        ortho([(69.0, yy - 2.5), (69.0, yy - 5.9)], lw=0.55, ms=4.2)

# =========================================================================== (d) timing of a cascade
letter(93.0, 38.6, 'd')
t = np.linspace(-0.25, 2.25, 2501); dt = t[1] - t[0]
Ta, tp, tr, ts = 1.7, 0.42, 0.35, 0.22
g = ((t >= 0) & (t < Ta)).astype(float)
tc = np.clip(t, 0, None)
r1 = np.where(t < 0, 0.80, 0.80 + 0.34 * (1 - np.exp(-tc / 0.16) * np.cos(9 * tc)))
r2 = np.where(t < 0, 0.70, 0.70 + 0.10 * (1 - np.exp(-tc / 0.16) * np.cos(9 * tc)))
q1 = np.zeros_like(t); q2 = np.zeros_like(t); s1 = np.ones_like(t); s2 = np.ones_like(t); t1 = t2 = None
for n in range(1, len(t)):
    q1[n] = q1[n - 1] + (dt if r1[n] >= 1 else -q1[n - 1] / tr * dt) if s1[n - 1] else 0.0
    s1[n] = s1[n - 1]
    if s1[n] and q1[n] >= tp: s1[n:] = 0; t1 = t[n]
    if t1 is not None and t[n] >= t1:
        r2[n] = 0.80 + 0.36 * (1 - np.exp(-(t[n] - t1) / 0.12) * np.cos(10 * (t[n] - t1)))
    q2[n] = q2[n - 1] + (dt if r2[n] >= 1 else -q2[n - 1] / tr * dt) if s2[n - 1] else 0.0
    s2[n] = s2[n - 1]
    if s2[n] and q2[n] >= tp: s2[n:] = 0; t2 = t[n]
r1 = np.where(s1 > 0, r1, 0.0); r2 = np.where(s2 > 0, r2, 0.0); q1 = np.where(s1 > 0, q1, np.nan); q2 = np.where(s2 > 0, q2, np.nan)
chi = (t < t2 + ts).astype(float)
X0, X1 = 110.0, 181.5
tx = lambda tt: X0 + (tt + 0.25) / 2.5 * (X1 - X0)
lanes = [(r'$g(t)$', g, (0, 1), C_RED, None), (r'$|F_1|/C_1$', r1, (0, 1.25), INK, 1.0), (r'$q_1/\tau_{\rm p}$', q1 / tp, (0, 1.1), GOLD_D, 1.0),
         (r'$|F_2|/C_2$', r2, (0, 1.25), INK, 1.0), (r'$q_2/\tau_{\rm p}$', q2 / tp, (0, 1.1), GOLD_D, 1.0), (r'$\chi_h$', chi, (0, 1), C_H, None)]
LH, Y0 = 5.4, 33.2
for k, (lab, y, (lo, hi), col, ref) in enumerate(lanes):
    yb = Y0 - k * LH; sc = lambda v: yb + 0.35 + (v - lo) / (hi - lo) * (LH - 1.5)
    ax.plot([X0, X1], [yb, yb], color='#b5b5b5', lw=0.35, zorder=1)
    if ref is not None:
        ax.plot([X0, X1], [sc(ref)] * 2, color=INK if 'F' in lab else GOLD_D, lw=0.4, ls=(0, (1.6, 1.2)), zorder=1)
    ax.plot(tx(t), sc(np.asarray(y, float)), color=col, lw=0.8, zorder=3)
    ax.text(X0 - 1.0, yb + LH / 2 - 0.5, lab, fontsize=FSS, ha='right', va='center')
ybot = Y0 - 5 * LH
for tt, lab in [(0, r'$0$'), (t1, r'$t_1$'), (t2, r'$t_2$'), (t2 + ts, ''), (Ta, r'$T_{\rm a}$')]:
    ax.plot([tx(tt)] * 2, [ybot, Y0 + LH - 0.5], color=MUTED, lw=0.35, ls=(0, (0.8, 1.2)), zorder=0)
    ax.text(tx(tt), ybot - 0.7, lab, fontsize=FSS, ha='center', va='top')
ax.annotate('', xy=(tx(t2 + ts), ybot + 2.0), xytext=(tx(t2), ybot + 2.0),
            arrowprops=dict(arrowstyle='<|-|>', lw=0.45, color=INK2, mutation_scale=3.4, shrinkA=0, shrinkB=0))
ax.text(tx(t2 + ts) + 0.6, ybot + 2.0, r'$\tau_{\rm s}$', fontsize=FSS, ha='left', va='center')
ax.text(tx(t1) + 0.6, Y0 - LH + 2.0, 'trip', fontsize=4.9, ha='left', va='center')
ax.text(tx(t2) + 0.6, Y0 - 3 * LH + 2.0, 'trip, island', fontsize=4.9, ha='left', va='center')
ax.text((X0 + X1) / 2, 1.1, 'time after attack onset', fontsize=FSS, ha='center', va='center')
savefig(fig, 'fig1_framework')
print('saved fig1_framework; t1, t2 =', round(t1, 3), round(t2, 3))
