"""Journal figure style (Elsevier double column 183 mm, Times, boxed axes with inward ticks)."""
import os
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

for f in glob.glob('/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf'):
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass

SINGLE = 252 / 72.27          # elsarticle 5p column width (88.6 mm)
DOUBLE = 522 / 72.27          # elsarticle 5p text width (183.5 mm)
FIG = os.environ.get('HOCERT_FIG', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'figures', 'elsevier'))
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['TeX Gyre Termes', 'Times New Roman', 'FreeSerif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 7.5,
    'axes.labelsize': 7.5,
    'axes.titlesize': 7.5,
    'legend.fontsize': 6.5,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'axes.linewidth': 0.7,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45,
    'xtick.major.size': 3.0, 'ytick.major.size': 3.0,
    'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'axes.titlepad': 3.0,
    'axes.labelpad': 2.0,
    'lines.linewidth': 1.1,
    'lines.markersize': 3.6,
    'lines.markeredgewidth': 0.6,
    'legend.frameon': True,
    'legend.fancybox': False,
    'legend.edgecolor': '#000000',
    'legend.facecolor': 'white',
    'legend.framealpha': 1.0,
    'legend.borderpad': 0.35,
    'patch.linewidth': 0.5,
    'legend.handlelength': 2.0,
    'legend.borderaxespad': 0.3,
    'legend.labelspacing': 0.3,
    'savefig.dpi': 600,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

# restrained palette: deep blue, crimson, ochre and black; greyscale readability via markers and dash patterns
P_BLUE, P_RED, P_OCHRE = '#1F4E8C', '#B2182B', '#A87400'
PH_R, PH_Y, PH_B = P_RED, P_OCHRE, P_BLUE     # names used by older scripts
C_H = P_BLUE        # higher-order model, lower bounds
C_S = P_RED         # Jacobian-matched surrogate
C_PI = P_OCHRE      # projection surrogate
C_P = '#000000'     # pairwise baseline
C_RED = P_RED       # attack signal, upper bounds
C_LIM = '#000000'   # relay limits
C_LB = '#5B84B1'
C_GOLD = P_OCHRE
C_GRP = P_OCHRE     # bus bars of control-group members
INK, INK2, MUTED = '#000000', '#404040', '#808080'
from hgdraw import GROUP_COLS
GRID_COLS = {'case39': C_H, 'case118': C_S, 'gb29': C_PI, 'pegase89': C_P}

STY = {
    'H': dict(color=C_H, ls='-', marker='o', label=r'$\mathcal{H}$'),
    'S': dict(color=C_S, ls='--', marker='s', label=r'$\mathcal{S}$'),
    'Pi': dict(color=C_PI, ls='-.', marker='^', label=r'$\Pi$'),
    'P': dict(color=C_P, ls=':', marker='v', label=r'$\mathcal{P}$'),
}


def _cut(cmap, a, b, n=256, name=None):
    """Part [a, b] of a standard colour map (a > b reverses it)."""
    return LinearSegmentedColormap.from_list(name or f'{cmap.name}_{a}_{b}', cmap(np.linspace(a, b, n)))


# single-hue colour maps without their pale ends: reds for counts and stresses, blues for ordered parameters such as the
# gain; signed changes run from the palette blue through grey to the palette red
SEQ = _cut(plt.cm.Reds, 0.42, 1.0, name='reds_cut')
SEQ_R = SEQ.reversed()
HOT = SEQ
BLUES = _cut(plt.cm.Blues, 0.38, 1.0, name='blues_cut')
DIV_LINE = LinearSegmentedColormap.from_list('blue_grey_red', [P_BLUE, '#8A8A8A', P_RED])
LOAD = DIV_LINE
DIVERGING = DIV_LINE


def text_on(cmap, norm, v, dark=INK):
    """Annotation colour that stays readable on the cell colour (white on dark cells)."""
    r, g, b, _ = cmap(norm(v))
    return 'white' if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else dark


def grid_axes(fig, nrows, ncols, left=0.07, right=0.985, bottom=0.09, top=0.95, wspace=0.42, hspace=0.55, **kw):
    """Uniform panel grid: every panel has the same size."""
    gs = fig.add_gridspec(nrows, ncols, left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace, **kw)
    return [[fig.add_subplot(gs[r, c]) for c in range(ncols)] for r in range(nrows)], gs


def panel(ax, s, x=-0.2, y=1.03, fs=8.5):
    ax.text(x, y, f'({s})', transform=ax.transAxes, fontsize=fs, fontweight='bold', va='bottom', ha='left')


def panel_cell(fig, ax, s, dx=-0.035, dy=0.012, fs=8.5):
    """Panel letter at the top-left corner of the grid cell (for axes shrunk by an equal aspect ratio)."""
    b = ax.get_subplotspec().get_position(fig)
    fig.text(b.x0 + dx, b.y1 + dy, f'({s})', fontsize=fs, fontweight='bold', va='bottom', ha='left')


# ---- standard layout shared by all result figures: two equal panels per row, fixed absolute margins ----
STD = dict(left=0.58, right=0.62, gap=0.92, top=0.30, bottom=0.46, vgap=0.62, h=1.72)
STD_W = (DOUBLE - STD['left'] - STD['right'] - STD['gap']) / 2       # panel width (in), identical in every figure


def std_grid(nrows, h=None):
    """Figure of full text width with nrows x 2 panels of identical size (STD_W x STD['h'] inches)."""
    h = STD['h'] if h is None else h
    H = STD['top'] + nrows * h + (nrows - 1) * STD['vgap'] + STD['bottom']
    fig = plt.figure(figsize=(DOUBLE, H))
    axs = []
    for r in range(nrows):
        row = []
        for c in range(2):
            x0 = STD['left'] + c * (STD_W + STD['gap'])
            y0 = H - STD['top'] - (r + 1) * h - r * STD['vgap']
            row.append(fig.add_axes([x0 / DOUBLE, y0 / H, STD_W / DOUBLE, h / H]))
        axs.append(row)
    return fig, axs


def std_letter(fig, ax, s, title=None):
    """Bold panel letter at a fixed absolute offset from the panel's top-left corner; optional centred title."""
    W, H = fig.get_size_inches(); b = ax.get_position()
    fig.text(b.x0 - 0.50 / W, b.y1 + 0.07 / H, f'({s})', fontsize=8.5, fontweight='bold', va='bottom', ha='left')
    if title:
        ax.set_title(title, fontsize=7.5, pad=4)


def std_cbar(fig, ax, mappable, label='', ticks=None):
    """Vertical colour bar of the panel's full height, at a fixed distance to its right."""
    W, H = fig.get_size_inches(); b = ax.get_position()
    cax = fig.add_axes([b.x1 + 0.07 / W, b.y0, 0.075 / W, b.height])
    cb = fig.colorbar(mappable, cax=cax)
    cb.ax.tick_params(labelsize=6.5, length=2, direction='out', right=True, left=False)
    if ticks is not None: cb.set_ticks(ticks)
    cb.set_label(label, fontsize=7, labelpad=2)
    cb.outline.set_linewidth(0.6)
    return cb


def net_axes(ax, fit=False, pad=0.04):
    """Network drawing inside a standard panel: no frame, equal aspect without shrinking the panel.
    fit=True centres the drawn data in the panel (limits matched to the panel's aspect ratio)."""
    ax.set_axis_off()
    if fit:
        fig = ax.figure; bb = ax.get_position()
        W = bb.width * fig.get_figwidth(); H = bb.height * fig.get_figheight()
        dl = ax.dataLim; cx, cy = (dl.x0 + dl.x1) / 2, (dl.y0 + dl.y1) / 2
        xr = max(dl.width, dl.height * W / H) * (1 + 2 * pad); yr = xr * H / W
        ax.set_xlim(cx - xr / 2, cx + xr / 2); ax.set_ylim(cy - yr / 2, cy + yr / 2)
    ax.set_aspect('equal', adjustable='datalim')


def savefig(fig, name):
    fig.savefig(f'{FIG}/{name}.pdf')
    fig.savefig(f'{FIG}/{name}.png', dpi=300)
    plt.close(fig)


def logticks(axis, vals, fmt='{:g}'):
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    axis.set_major_locator(FixedLocator(vals)); axis.set_major_formatter(FixedFormatter([fmt.format(v) for v in vals]))
    axis.set_minor_formatter(NullFormatter())


def boxstrip(ax, data, pos, color, width=0.5, marker='o', ms=2.2, spread=0.32, log=False, zorder=3, show_points=True,
             mfc='none'):
    """Box plot (median, quartiles, 5--95% whiskers) with evenly spread raw points beside it."""
    data = [np.asarray(d, float)[np.isfinite(d)] for d in data]
    bp = ax.boxplot(data, positions=pos, widths=width, whis=(5, 95), showfliers=False, patch_artist=True, zorder=zorder,
                    medianprops=dict(color=color, lw=1.4), boxprops=dict(facecolor='white', edgecolor=color, lw=0.8),
                    whiskerprops=dict(color=color, lw=0.7), capprops=dict(color=color, lw=0.7))
    if show_points:
        for d, p in zip(data, pos):
            if len(d) == 0: continue
            o = np.argsort(np.argsort(d))
            off = (o / max(len(d) - 1, 1) - 0.5) * spread * width * 2 if len(d) > 1 else np.zeros(1)
            ax.plot(p + off[np.random.default_rng(0).permutation(len(d))] * 0.9, d, ls='none', marker=marker, ms=ms,
                    mfc=color if mfc is None else mfc, mec=color, mew=0.5, zorder=zorder - 1)
    return bp


def side_legend(ax, handles, loc='upper left', ncol=1, **kw):
    return ax.legend(handles=handles, loc=loc, ncol=ncol, frameon=False, **kw)
