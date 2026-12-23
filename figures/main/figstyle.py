#!/usr/bin/env python3
"""
figstyle.py -- shared publication style for the TAPT-PINN JAMES figures.

Single source of truth for the colour code, line styles, sizing and the discrete
Lauritzen field colormap, so that every figure in plots/figures_v2/ is mutually
consistent. Imported by each plot_f*.py script; those scripts stay individually
runnable from results/.
"""
import os
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(os.path.dirname(HERE))
FIGDIR = os.path.join(RESULTS, "plots", "figures_v2")
RUNS_PRIMARY = os.path.join(RESULTS, "runs")
RUNS_ALT = RUNS_PRIMARY
DIAG_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "diagnostics")

MM = 1 / 25.4
COL1, COL2 = 95 * MM, 190 * MM          # AGU/JAMES single and double column

# ---------------------------------------------------------------- rc ---------
RC = {
    "font.family": "serif", "font.size": 8.5, "axes.linewidth": 0.7,
    "savefig.dpi": 300, "figure.dpi": 150,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
    "axes.labelsize": 8.5, "legend.fontsize": 8.0,
    "axes.titlesize": 9.0,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "lines.linewidth": 1.35,
}


def use_style():
    plt.rcParams.update(RC)


# ------------------------------------------------------------- colours -------
# One colour code across every figure, colourblind-safe (Okabe-Ito).
C_ARM = {
    "full": "#0072B2", "noPC": "#E69F00", "noSplit": "#009E73",
    "none": "#D55E00", "scratch": "#555555", "misaligned": "#CC79A7",
}
# Line style also distinguishes every arm, so the figures survive greyscale print.
LS_ARM = {
    "full": "-", "noPC": (0, (5, 1.3)), "noSplit": (0, (1.6, 1.3)),
    "none": (0, (4, 1.3, 1, 1.3)), "scratch": (0, (3, 1.6)),
    "misaligned": (0, (2, 1.1, 1, 1.1)),
}
LABEL_ARM = {
    "full": "full (PCGrad, $K{=}4$)", "noPC": "noPC ($K{=}4$)",
    "noSplit": "noSplit ($K{=}1$)", "none": "none ($K{=}1$, no PCGrad)",
    "scratch": "from scratch", "misaligned": "misaligned",
}
C_MODE = {"none": "#555555", "soft": "#0072B2", "hard": "#D55E00"}
EXACT_KW = dict(color="black", ls="--", lw=1.2)

# ---- Stage RM (maximum-principle / bound-mode study) -------------------------
# Colour encodes the bound mode, line style encodes the initialisation route, so
# every RM curve is separable in greyscale.
LS_ROUTE = {"scratch": (0, (1.6, 1.3)), "fromPT": "-", "chainB": (0, (4, 1.4))}
ROUTE_LABEL = {"scratch": "from scratch", "fromPT": r"transfer TC2$\to$TC3",
               "chainB": r"chained TC1$\to$TC2$\to$TC3"}
MODE_LABEL = {"none": "no bounds", "soft": "soft bounds", "hard": "hard bounds"}
RM_ROUTES = ["scratch", "fromPT", "chainB"]
RM_MODES = ["none", "soft", "hard"]
# The seven cells that were actually run; chainB was run for hard bounds only.
RM_CELLS = [(r, m) for r in RM_ROUTES for m in RM_MODES
            if not (r == "chainB" and m in ("none", "soft"))]

ARM_ORDER = ["full", "noPC", "noSplit", "none"]
CONFIGS = ["TC1to2", "TC1to3", "TC2to3"]
CONFIG_LABEL = {
    "TC1to2": r"TC1$\rightarrow$TC2 (cosine bells)",
    "TC1to3": r"TC1$\rightarrow$TC3 (slotted cylinders)",
    "TC2to3": r"TC2$\rightarrow$TC3 (slotted cylinders)",
}

# Discrete Lauritzen / DCMIP field scale, identical to generate_showcase.py:
# violet background, under/over clamps.
_LEVELS = np.array([0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0])
_COLORS = ["#7b2fbe", "#3b2fd0", "#0050ff", "#00a0ff",
           "#00d0a0", "#40c000", "#e8e000", "#ff9000", "#ff2000"]
FIELD_CMAP = mcolors.ListedColormap(_COLORS)
FIELD_CMAP.set_under("#7b2fbe")
FIELD_CMAP.set_over("#ff2000")
FIELD_NORM = mcolors.BoundaryNorm(_LEVELS, ncolors=len(_COLORS))
DIFF_CMAP = "RdBu_r"


# --------------------------------------------------------------- helpers -----
def panel_letter(ax, s, x=0.022, y=0.965, **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            va="top", ha="left", zorder=8, **kw)


def run_dir(run_id):
    p = os.path.join(RUNS_PRIMARY, run_id)
    return p if os.path.isdir(p) else os.path.join(RUNS_ALT, run_id)


def load_cube(run_id):
    d = run_dir(run_id)
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    return np.load(os.path.join(d, meta["prediction_file"]))


def load_results():
    import pandas as pd
    return pd.read_csv(os.path.join(HERE, "consolidated_results_v2.csv"))


def load_curves():
    return np.load(os.path.join(HERE, "loss_curves.npz"))


def diagnostics():
    """Import the canonical metric module (never reimplement a metric)."""
    sys.path.insert(0, DIAG_DIR)
    import diagnostics_matrix as dm
    return dm


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf/.png -> {FIGDIR}")


def best_runs(res, family, config, arms, route=None):
    """Lowest-l2 run per arm, excluding runs flagged degenerate."""
    out = {}
    for a in arms:
        s = res[(res.family == family) & (res.config == config) & (res.arm == a)
                & (~res.degenerate)]
        if route is not None:
            s = s[s.route == route]
        if len(s):
            out[a] = s.loc[s.l2.idxmin()]
    return out
