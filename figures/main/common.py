#!/usr/bin/env python3
"""
common.py -- paths, run registry, loaders and statistics shared by every figure script.

All reads go to the repository, TAPT_DATA or TAPT_OUT (paths.py). An audit hook records
every file the process opens; each figure script writes that list to data/_reads_<fig>.txt
and stops if any path under the home folder lies outside the allowed roots.

Re-prediction layout (read from report.md and repredict.py of both folders):
  <run>/pred_fixed.npy         (13, 150, 75) h at TIMES, each time from its own window
                               (k = min(4, floor(t/1.25)+1); a boundary time uses the window
                               that starts there)
  <run>/pred_boundary_end.npy  (3, 150, 75) h of the window that ENDS at 1.25, 2.5, 3.75
  grid  lambda = linspace(-pi, pi, 150), theta = linspace(-pi/2, pi/2, 75), indexing 'ij'
"""
import os
import sys
import json

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

_READS = set()


def _audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0])
        if os.path.isabs(p):
            _READS.add(os.path.realpath(p))


sys.addaudithook(_audit)

import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
import matplotlib                        # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

import style_ext as sx                   # noqa: E402
from style_ext import fs, ex, AUB, PRO, paths   # noqa: E402

sys.path.insert(0, paths.DIAG)
import diagnostics_matrix as dm          # noqa: E402  (grid, IC, run_diagnostics, filament)

# diagnostics_matrix sets its own rcParams on import; restore matplotlib defaults and apply
# figstyle's rc so every figure has exactly the style of the earlier (mass) figures.
matplotlib.rcdefaults()
fs.use_style()
sx.use_bold_style()                      # Fonts v3: 9 pt bold everywhere (style_ext)

OUT = paths.OUT_MAIN
FIGS, DATA = os.path.join(OUT, "figs"), os.path.join(OUT, "data")
F1 = paths.PRED_FIRST          # folder 1 (Stage A, B, C)
F2 = paths.PRED_SECOND                    # folder 2 (RB, RBx, RM)
MC = paths.MASS
MCR = os.path.join(MC, "repredict_mc")                       # K = 1 runs, A_PT-TC1 s43/44
RUNS = paths.RUNS
V5 = paths.V5
ALLOWED = (paths.REPO + os.sep, paths.TAPT_DATA + os.sep, paths.TAPT_OUT + os.sep)

TIMES = np.array([0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 3.75, 4.0, 4.5, 5.0])
IDX = {float(t): i for i, t in enumerate(TIMES)}
BOUNDS = (1.25, 2.5, 3.75)
SEEDS = (42, 43, 44)
LON = np.degrees(dm.x_arr)        # -180 .. 180
LAT = np.degrees(dm.y_arr)        # -90 .. 90
EQ = int(np.argmin(np.abs(dm.y_arr)))    # theta = 0 row (index 37, exactly 0)

# ---------------------------------------------------------------- switch -------------
# Slotted-cylinder from-scratch baseline: "stageA" (A_PT-TC3, folder 1) or "rm"
# (RM_TC3_scratch_none, folder 2). Environment variable BASELINE_S overrides the default.
BASELINE_S = os.environ.get("BASELINE_S", "stageA")
assert BASELINE_S in ("stageA", "rm")

TARGET = {"GC": 2, "GS": 3, "CS": 3}


def run_ids(conf, route, baseline_s=None):
    """[(run_id, folder_dir)] for one configuration and route (G->C 'GC', 'GS', 'CS')."""
    b = baseline_s or BASELINE_S
    tc = TARGET[route]
    if conf == "scratch":
        if tc == 2:
            ids = [(f"A_PT-TC2_seed{s}", F1) for s in SEEDS]
        elif b == "stageA":
            ids = [(f"A_PT-TC3_seed{s}", F1) for s in SEEDS]
        else:
            ids = [(f"RM_TC3_scratch_none_seed{s}", F2) for s in SEEDS]
    elif conf == "scratch_G":            # Gaussian hills from scratch (Fig 14b only)
        ids = [("A_PT-TC1_seed42", F1), ("A_PT-TC1_seed43", MCR), ("A_PT-TC1_seed44", MCR)]
    elif conf == "scratch_k1":           # single network from scratch, target of `route`
        ids = [(f"RA_PT-TC{tc}_noSplit_seed{s}", MCR) for s in SEEDS]
    else:
        name = {"tapt": "RB_{c}_full", "nopc": "RB_{c}_noPC", "tapt_k1": "RB_{c}_noSplit",
                "mis": "RBx_{c}_misaligned", "fwo": None,
                "none": "RM_TC3_fromPT_none", "soft": "RM_TC3_fromPT_soft",
                "hard": "RM_TC3_fromPT_hard"}[conf]
        cfg = {"GC": "TC1to2", "GS": "TC1to3", "CS": "TC2to3"}[route]
        if conf == "fwo":
            base = {"GC": "B_TC1to2_strat3", "GS": "B_TC1to3_strat3",
                    "CS": "C_TC2to3_fromPT_strat3"}[route]
            ids = [(f"{base}_seed{s}", F1) for s in SEEDS]
        else:
            if conf in ("mis",) and route == "GS":
                return []                # misaligned exists only for G->C and C->S
            if conf in ("none", "soft", "hard") and route != "CS":
                return []
            folder = MCR if conf == "tapt_k1" else F2
            ids = [(name.format(c=cfg) + f"_seed{s}", folder) for s in SEEDS]
    for rid, _ in ids:
        assert not ex.is_excluded(rid) and "chainB_hard" not in rid, rid
    return ids


def seed_of(rid):
    return int(rid.rsplit("seed", 1)[1])


_H0 = {}


def h0(tc):
    if tc not in _H0:
        _H0[tc] = dm.IC[tc](dm.X_g, dm.Y_g)
    return _H0[tc]


def h0_range(tc):
    h = h0(tc)
    return float(h.max() - h.min())


def pred(rid, folder):
    p = np.load(os.path.join(folder, rid, "pred_fixed.npy"))
    t = np.load(os.path.join(folder, rid, "times.npy"))
    assert p.shape == (13, 150, 75) and np.allclose(t, TIMES), (rid, p.shape, t)
    return p


def pred_end(rid, folder):
    p = np.load(os.path.join(folder, rid, "pred_boundary_end.npy"))
    b = np.load(os.path.join(folder, rid, "boundary_times.npy"))
    assert p.shape == (3, 150, 75) and np.allclose(b, BOUNDS), (rid, p.shape, b)
    return p


def l2_T(rid, folder, tc):
    return dm.run_diagnostics(pred(rid, folder)[12:13], h0(tc))["l2"]


def jumps(rid, folder, tc):
    """max over grid |h_end(window k) - h_start(window k+1)| at 1.25, 2.5, 3.75 (abs)."""
    p, e = pred(rid, folder), pred_end(rid, folder)
    return np.array([np.abs(e[j] - p[IDX[b]]).max() for j, b in enumerate(BOUNDS)])


def mean_sd(v):
    v = np.asarray(v, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def median_seed(rows):
    """rows: [(rid, folder, l2T)] -> the row whose l2 at T is the median of the three."""
    s = sorted(rows, key=lambda r: r[2])
    return s[len(s) // 2]


# ---------------------------------------------------------------- tables -------------
def f1_metrics():
    return pd.read_csv(os.path.join(F1, "metrics_per_run_fixed.csv"))


def f2_metrics():
    return pd.read_csv(os.path.join(F2, "metrics_per_run_fixed.csv"))


def table_l2(rid, folder):
    """l2 at T as written by the repredict tables (for cross-checking only)."""
    if folder == F1:
        d = f1_metrics(); return float(d.loc[d.run_id == rid, "T_l2"].iloc[0])
    if folder == F2:
        d = f2_metrics(); return float(d.loc[d.run_id == rid, "l2_T"].iloc[0])
    return float("nan")


# ---------------------------------------------------------------- drawing ------------
def bars(ax, groups, confs, values, width=0.8, ylabel=None, fmt=None):
    """Grouped bars: groups (x labels) x confs. values[(g, c)] = list of per-seed values
    (missing key = bar not drawn). Bar = mean, error bar = SD (ddof 1), dots = seeds.
    Never colour alone: each bar carries its configuration marker near the base (and a
    hatch where style_ext.HATCH has one); legends use bar_handles()."""
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    n = len(confs)
    w = width / n
    rows = []
    for gi, g in enumerate(groups):
        present = [c for c in confs if (g, c) in values]
        for ci, c in enumerate(present):
            x = gi - width / 2 + w * (ci + 0.5) + (n - len(present)) * w / 2
            v = np.asarray(values[(g, c)], float)
            m, sd = mean_sd(v)
            draw_bar(ax, x, m, w * 0.88, c)
            ax.plot([x], [0.022], marker=sx.MARKER[c], ms=4.2, mfc="white", mec="black",
                    mew=0.7, ls="", transform=tr, zorder=5, clip_on=False)
            if len(v) > 1:
                ax.errorbar(x, m, yerr=sd, color="black", lw=0.8, capsize=2, zorder=3)
            jit = np.linspace(-0.22, 0.22, len(v)) * w
            ax.scatter(x + jit, v, s=7, color="white", edgecolor="black", lw=0.5, zorder=4)
            rows.append((g, c, m, sd, len(v), *v))
    ax.set_xticks(range(len(groups)))
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", lw=0.5)
    return rows


def draw_bar(ax, x, m, width, c, hatch=None):
    h = hatch or sx.HATCH.get(c)
    if h:
        ax.bar(x, m, width, color="white", edgecolor=sx.COLOR[c], hatch=h, lw=0.9, zorder=2)
    else:
        ax.bar(x, m, width, color=sx.COLOR[c], edgecolor="none", zorder=2)


def bar_handles(confs):
    """Legend handles for bars: coloured (or hatched) patch + the configuration marker."""
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    H = []
    for c in confs:
        h = sx.HATCH.get(c)
        p = (Patch(fc="white", ec=sx.COLOR[c], hatch=h, lw=0.9) if h else
             Patch(fc=sx.COLOR[c], ec="none"))
        H.append((p, Line2D([], [], marker=sx.MARKER[c], ms=4.2, mfc="white", mec="black",
                            mew=0.7, ls="")))
    return H, [sx.LABEL[c] for c in confs]


def bar_legend(ax_or_fig, confs, **kw):
    from matplotlib.legend_handler import HandlerTuple
    H, L = bar_handles(confs)
    kw.setdefault("framealpha", 0.92)
    kw.setdefault("fontsize", 8.0)
    return ax_or_fig.legend(H, L, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
                            **kw)


def line(ax, x, y, c, **kw):
    """A configuration as a line: fixed colour, marker and line style."""
    kw.setdefault("ms", 3.4)
    kw.setdefault("lw", 1.2)
    return ax.plot(x, y, color=sx.COLOR[c], marker=sx.MARKER[c], ls=sx.LS[c],
                   label=kw.pop("label", sx.LABEL[c]), **kw)


def dedup_legend(ax, **kw):
    h, l = ax.get_legend_handles_labels()
    seen, H, L = set(), [], []
    for hh, ll in zip(h, l):
        if ll and ll not in seen:
            seen.add(ll); H.append(hh); L.append(ll)
    kw.setdefault("framealpha", 0.92)
    kw.setdefault("fontsize", 8.0)
    return ax.legend(H, L, **kw)


# Map panels (Lauritzen et al. 2012 Fig. 1 look): longitude 0..2 pi, the -pi..pi grid rolled so
# the two features (5 pi/6 and 7 pi/6) sit mid-panel. The grid column lambda = -pi duplicates
# lambda = +pi (periodic) and is not drawn.
ORD = np.r_[np.where(LON > 0)[0], np.where(LON < 0)[0][1:]]
LONR = np.radians(np.where(LON[ORD] < 0, LON[ORD] + 360.0, LON[ORD]))   # 0..2 pi
LATR = dm.y_arr                                                        # -pi/2..pi/2
XT = [0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]
XTL = ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]
YT, YTL = [-np.pi / 2, 0, np.pi / 2], [r"$-\pi/2$", "0", r"$\pi/2$"]


def field_axes(ax, xlabel=True, ylabel=True, compact=False):
    """compact: narrow panels label only 0, pi, 2 pi (graticule stays at every pi/2)."""
    ax.set_xlim(0, 2 * np.pi); ax.set_ylim(-np.pi / 2, np.pi / 2)
    ax.set_xticks(XT); ax.set_yticks(YT)
    xtl = [l if (not compact or i % 2 == 0) else "" for i, l in enumerate(XTL)]
    ax.set_xticklabels(xtl if xlabel else [])
    ax.set_yticklabels(YTL if ylabel else [])
    if xlabel:
        ax.set_xlabel(r"Longitude $\lambda$")
    if ylabel:
        ax.set_ylabel(r"Latitude $\theta$")
    for x in XT[1:-1]:
        ax.axvline(x, color="white", ls=(0, (3, 2)), lw=0.45, zorder=3)
    ax.axhline(0, color="white", ls=(0, (3, 2)), lw=0.45, zorder=3)
    ax.set_aspect("equal")


def draw_field(ax, h, kind="h", lim=None):
    """h (150 x 75 grid) as a discrete map; kind 'h' (field) or 'e' (error, +-lim)."""
    hh = h[ORD].T
    if kind == "h":
        return ax.pcolormesh(LONR, LATR, hh, cmap=sx.FIELD_CMAP, norm=sx.FIELD_NORM,
                             shading="nearest", rasterized=True)
    cmap, norm, _ = sx.err_norm(lim)
    return ax.pcolormesh(LONR, LATR, hh, cmap=cmap, norm=norm, shading="nearest",
                         rasterized=True)


def field_colorbar(fig, im, axes=None, cax=None, **kw):
    """One horizontal colour bar for a block of field panels, a tick at every 0.1."""
    if cax is None:
        kw.setdefault("shrink", 0.8); kw.setdefault("aspect", 45); kw.setdefault("pad", 0.02)
    cb = fig.colorbar(im, ax=None if cax is not None else axes, cax=cax,
                      orientation="horizontal", extend="both", ticks=sx.FIELD_LEVELS, **kw)
    cb.set_label(r"$h$ (below 0: grey; above 1.0: black)")
    cb.ax.set_xticklabels([f"{v:.1f}" for v in sx.FIELD_LEVELS])
    return cb


def err_colorbar(fig, im, lim, axes=None, cax=None, label=r"$h - h_0$",
                 orientation="horizontal", **kw):
    _, _, lev = sx.err_norm(lim)
    if cax is None:
        kw.setdefault("aspect", 30 if orientation == "horizontal" else 15)
        kw.setdefault("pad", 0.02)
    cb = fig.colorbar(im, ax=None if cax is not None else axes, cax=cax,
                      orientation=orientation, extend="both",
                      ticks=np.linspace(-lim, lim, 5), **kw)
    cb.set_label(label)
    return cb


def eq_profile_axes(ax, xlabel=True, zoom=True):
    """Same radian axis as the maps; zoom = pi/2..3 pi/2, where both features lie."""
    if zoom:
        ax.set_xlim(np.pi / 2, 3 * np.pi / 2)
        ax.set_xticks([np.pi / 2, 3 * np.pi / 4, np.pi, 5 * np.pi / 4, 3 * np.pi / 2])
        ax.set_xticklabels([r"$\pi/2$", "", r"$\pi$", "", r"$3\pi/2$"] if xlabel else [])
    else:
        ax.set_xlim(0, 2 * np.pi)
        ax.set_xticks(XT); ax.set_xticklabels(XTL if xlabel else [])
    if xlabel:
        ax.set_xlabel(r"Longitude $\lambda$ ($\theta = 0$)")
    ax.grid(True, alpha=0.25, lw=0.5)


def eq(h):
    """h along the equator (theta = 0 row), on LONR."""
    return h[ORD, EQ]


def field_rows(panel, h):
    """Long-format rows of exactly what a map panel shows (lon 0..2 pi, lat, value)."""
    L, A = np.meshgrid(LONR, LATR, indexing="ij")
    return pd.DataFrame({"panel": panel, "lon_rad": L.ravel(), "lat_rad": A.ravel(),
                         "value": h[ORD].ravel()})


CHECKS = []


def check(fig, item, plotted, expected, kind="auto", note=""):
    """PASS if |plotted - expected| <= tol: l2 3 decimals (0.0005), l_f 0.5 points,
    otherwise half a unit of the last digit given in `expected` (a string)."""
    if kind == "lf_range":                 # expected "lo to hi", l_f tolerance 0.5 points
        lo, hi = (float(x) for x in expected.split(" to "))
        ok = lo - 0.5 <= plotted <= hi + 0.5
        CHECKS.append(dict(figure=fig, item=item, plotted=round(float(plotted), 6),
                           expected=expected, tolerance=0.5,
                           status="PASS" if ok else "MISMATCH", note=note))
        return ok
    e = float(expected)
    if kind == "l2":
        tol = 0.0005
    elif kind == "lf":
        tol = 0.5
    else:
        dec = len(expected.split(".")[1]) if "." in expected else 0
        tol = 0.5 * 10 ** (-dec)
    ok = (plotted <= e + 1e-12) if kind == "le" else (abs(plotted - e) <= tol + 1e-12)
    if kind == "le":
        tol, expected = 0.0, f"<= {expected}"
    CHECKS.append(dict(figure=fig, item=item, plotted=round(float(plotted), 6),
                       expected=expected, tolerance=tol,
                       status="PASS" if ok else "MISMATCH", note=note))
    return ok


def corner(ax, s, loc="lower right"):
    x, ha = (0.97, "right") if "right" in loc else (0.03, "left")
    y, va = (0.04, "bottom") if "lower" in loc else (0.96, "top")
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=9)


def save(fig, name):
    """PDF + 300 dpi PNG into fs.FIGDIR (= FIGS). Fonts v3: style_ext.bold_all(fig) just before
    writing (every text 9 pt bold, panel letters 10 pt), then the figure is written at exactly
    its drawn size (no bbox_inches='tight' crop), so the PDF page width is the print width and
    the font sizes in the PDF are the printed sizes. Before writing, the layout check of
    map_layout (text overlaps, legends or in-panel text on data, text outside the figure) is
    run and written to DATA/_fonts_v3_layout_<name>.csv."""
    assert fs.FIGDIR == FIGS
    sx.bold_all(fig)
    import map_layout as ml
    ml.layout_report(fig, name, DATA)
    os.makedirs(fs.FIGDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fs.FIGDIR, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png -> {fs.FIGDIR}")


def write_csv(name, df):
    df.to_csv(os.path.join(DATA, f"{name}.csv"), index=False)


def finish(name, used):
    """Write the run list and the audited read list; fail on any read outside the roots."""
    reads = sorted(p for p in _READS if p.startswith(paths.HOME))
    bad = [p for p in reads if not (p.startswith(ALLOWED) or "/.cache/" in p
                                    or "/.config/matplotlib" in p or "/miniconda3/" in p or p.startswith(paths.PYENV))]
    data_reads = [p for p in reads if p.startswith(ALLOWED)]
    with open(os.path.join(DATA, f"_reads_{name}.txt"), "w") as f:
        f.write("# files opened under the allowed roots\n")
        f.write("\n".join(data_reads) + "\n")
        f.write("# other files under the home folder opened (python env, matplotlib cache)\n")
        f.write("\n".join(p for p in reads if p not in data_reads) + "\n")
    with open(os.path.join(DATA, f"_runs_{name}.json"), "w") as f:
        json.dump(used, f, indent=1)
    pd.DataFrame(CHECKS, columns=["figure", "item", "plotted", "expected", "tolerance",
                                  "status", "note"]).to_csv(
        os.path.join(DATA, f"_checks_{name}.csv"), index=False)
    excl = [p for p in reads if any(r in p for r in ex.EXCLUDE_RUNS) or "chainB_hard" in p]
    assert not bad, f"reads outside allowed roots: {bad}"
    assert not excl, f"excluded runs read: {excl}"
    print(f"{name}: {len(data_reads)} data files read, all under allowed roots")
