#!/usr/bin/env python3
"""
style_ext.py -- style of the Results figures, built on the figures_v2 style.

Imported unchanged (STYLE ONLY):
  results/plots/analysis/figstyle.py   use_style, COL2, MM, panel_letter, save, EXACT_KW
  results/plots/mass_conservation_v1/scripts/exclusions.py  (= figures_v3/exclusions.py)
Never used for any number: fs.load_cube, fs.load_results, fs.load_curves,
consolidated_results_v2.csv, numbers_for_text.md, figure_manifest.md (old 6-slice cubes,
wrong windows at t = 1..4, old mass / filament values, chainB hard).

Set on the imported module object only (the file is not edited): fs.FIGDIR (output folder),
fs.RUNS_ALT / fs.DIAG_DIR (they point outside the allowed roots; never used for reads).
Added here (2026-10-15 update, overrides figstyle C_ARM / C_MODE where they differ):
  * configuration colour (Okabe-Ito), marker, line style;
  * discrete map style after Lauritzen et al. (2012) Fig. 1 (longitude 0..2 pi, radian ticks,
    white dashed graticule, discrete RdYlBu_r 0.0..1.0 by 0.1 with distinct under / over).
"""
import os
import sys
import importlib.util

sys.dont_write_bytecode = True          # never write __pycache__ next to imported files

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (paths.py)
import paths  # noqa: E402
AUB = paths.TAPT_DATA
PRO = paths.TAPT_DATA
OUT = paths.OUT_MAIN
FIGSTYLE_DIR = paths.FIG_MAIN
sys.path.insert(0, FIGSTYLE_DIR)

import numpy as np                       # noqa: E402
import matplotlib                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402

import figstyle as fs                    # noqa: E402  (results/plots/analysis/figstyle.py)
assert os.path.dirname(os.path.abspath(fs.__file__)) == FIGSTYLE_DIR

_spec = importlib.util.spec_from_file_location(
    "exclusions", paths.EXCLUSIONS)
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)

fs.FIGDIR = os.path.join(OUT, "figs")
fs.RUNS_PRIMARY = paths.RUNS
fs.RUNS_ALT = paths.RUNS
fs.DIAG_DIR = paths.DIAG

# ---- configurations: label, colour, marker, line style (fixed in every figure) ----------
DASH, DASHDOT = (0, (4.5, 1.8)), (0, (5, 1.6, 1.3, 1.6))
CONF = {
    "scratch": ("From scratch",      "#555555", "o", "-"),
    "tapt":    ("TAPT-PINN",         "#0072B2", "s", "-"),
    "none":    ("No bound",          "#0072B2", "s", "-"),    # = TAPT-PINN configuration C->S
    "mis":     ("Misaligned",        "#CC79A7", "^", DASH),
    "fwo":     ("First-window-only", "#E69F00", "D", DASHDOT),
    "soft":    ("Soft",              "#009E73", "^", DASH),
    "hard":    ("Hard",              "#D55E00", "X", (0, (5, 1))),   # densely dashed
    # variants: parent colour with hatching (Fig13)
    "nopc":    ("TAPT-PINN without PCGrad", "#0072B2", "s", "-"),
}
LABEL = {k: v[0] for k, v in CONF.items()}
COLOR = {k: v[1] for k, v in CONF.items()}
MARKER = {k: v[2] for k, v in CONF.items()}
LS = {k: v[3] for k, v in CONF.items()}
HATCH = {"nopc": "\\\\\\\\\\"}
HATCH_K1 = "/////"
EXACT_KW = dict(fs.EXACT_KW)              # black dashed

PROFILE = {1: "G", 2: "C", 3: "S"}
PROFILE_NAME = {1: "Gaussian hills", 2: "Cosine bells", 3: "Slotted cylinders"}
ROUTE_TC = {"GC": (1, 2), "GS": (1, 3), "CS": (2, 3)}
ROUTE_LABEL = {r: rf"{PROFILE[a]}$\rightarrow${PROFILE[b]}" for r, (a, b) in ROUTE_TC.items()}

# ---- map style (Lauritzen et al. 2012, Fig. 1 look) ---------------------------------------
# Field: discrete RdYlBu_r (the Figure 1 colormap), levels 0.0..1.0 by 0.1. Under (< 0) and
# over (> 1) colours were chosen by CAM02-UCS distance to all ten bins under normal vision
# and deuteranopia / protanopia / tritanopia simulation: black (min dE 28.8, also clear in
# greyscale) for over, mid grey (min dE 21 to every bin and to black) for under.
FIELD_LEVELS = np.round(np.arange(0.0, 1.01, 0.1), 10)
FIELD_CMAP = mcolors.ListedColormap(plt.get_cmap("RdYlBu_r", 10)(np.arange(10)),
                                    name="RdYlBu_r_10")
FIELD_CMAP.set_under("#808080")
FIELD_CMAP.set_over("#000000")
# Last edge 1 + 1e-6: BoundaryNorm sends a value equal to the top edge to "over", which would
# paint the exact plateau h0 = 1.0 black. Only h > 1.000001 is drawn as over-range.
FIELD_EDGES = np.r_[FIELD_LEVELS[:-1], 1.0 + 1e-6]
FIELD_NORM = mcolors.BoundaryNorm(FIELD_EDGES, ncolors=10)
ERR_NLEV = 11      # error bins: odd, so one white bin is centred on 0 (symmetric, extend both)


def err_norm(lim):
    lev = np.linspace(-lim, lim, ERR_NLEV + 1)
    cmap = plt.get_cmap("RdBu_r", ERR_NLEV + 2)
    return cmap, mcolors.BoundaryNorm(lev, ncolors=cmap.N, extend="both"), lev


def nice_limit(x):
    """Round a positive error limit up to 1, 2, 2.5 or 5 x 10^k so the 10 levels are tidy."""
    k = np.floor(np.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if m * 10 ** k >= x - 1e-12:
            return float(m * 10 ** k)


# Print widths (Copernicus): full width 17.6 cm, single column 8.3 cm. figstyle's COL2 / COL1
# (190 / 95 mm, AGU) are wider than the print widths, so figures drawn at them would be scaled
# down in print and their fonts would shrink; every figure is now drawn at its print width.
WIDTH = 176 * fs.MM                        # full width, 6.93 in
WIDTH1 = 83 * fs.MM                        # single column, 3.27 in
BOUNDS = (1.25, 2.5, 3.75)
FONT = 9.0                                 # Fonts v3: every text 9 pt bold ...
FONT_LETTER = 10.0                         # ... panel letters (a), (b), ... 10 pt bold
FONT_SMALL = 6.5                           # legends and colour bars (user, 2026-12-11)
FONT_MIN = FONT_SMALL


def use_bold_style():
    """Fonts v3 rcParams: one text size (9 pt), everything bold, mathtext bold too."""
    plt.rcParams.update({
        "font.size": FONT, "font.weight": "bold",
        "axes.labelsize": FONT, "axes.labelweight": "bold",
        "axes.titlesize": FONT, "axes.titleweight": "bold",
        "xtick.labelsize": FONT, "ytick.labelsize": FONT,
        "legend.fontsize": FONT_SMALL, "legend.title_fontsize": FONT_SMALL,
        "figure.titlesize": FONT, "figure.titleweight": "bold",
        "mathtext.default": "bf",
        "savefig.pad_inches": 0.03,        # figures are saved at exactly their print width
    })


_LETTER = __import__("re").compile(r"^\([a-z]\)$")


def bold_all(fig):
    """Every text bold. Sizes: 9 pt (axis labels, tick labels, titles, in-panel text),
    panel letters "(a)".."(z)" 10 pt, legend texts and titles and every colour bar text
    (tick labels, label, offset) 6.5 pt. Returns the number of texts set."""
    from matplotlib.text import Text
    from matplotlib.legend import Legend
    from matplotlib.axes import Axes
    fig.draw_without_rendering()       # create lazily made tick labels (colour bars, log axes)
    small = set()
    for lg in fig.findobj(Legend):
        small.update(id(t) for t in lg.findobj(Text))
    for ax in fig.findobj(Axes):
        if hasattr(ax, "_colorbar"):
            small.update(id(t) for t in ax.findobj(Text))
    n = 0
    for t in fig.findobj(Text):
        s = t.get_text()
        if not s.strip():
            continue
        t.set_fontweight("bold")
        if id(t) in small:
            t.set_fontsize(FONT_SMALL)
        else:
            t.set_fontsize(FONT_LETTER if _LETTER.match(s.strip()) else FONT)
        n += 1
    return n


def boundary_lines(ax):
    for b in BOUNDS:
        ax.axvline(b, color="0.55", ls=":", lw=0.6, zorder=1)


def panel_letter(ax, i, on_map=False, **kw):
    if on_map:                      # white with a thin dark outline: readable on any bin
        from matplotlib import patheffects as pe
        kw.setdefault("color", "white")
        kw.setdefault("path_effects", [pe.withStroke(linewidth=1.6, foreground="black")])
    fs.panel_letter(ax, f"({'abcdefghijklmnop'[i]})", **kw)
