#!/usr/bin/env python3
"""
supp_common.py -- Supplement figures: reuses results_figs_v1/scripts/common.py unchanged.

common.py (paths, loaders, map helpers, check(), save(), finish(), audit hook) and
style_ext.py / figstyle.py are imported as they are. Only the OUTPUT locations are set on the
imported module objects (the files are not edited), exactly as style_ext does for figstyle:
    common.FIGS, common.DATA, figstyle.FIGDIR -> supp_figs_v1/figs, supp_figs_v1/data
so common.save() and common.finish() write here and never into results_figs_v1.

Run registry (configuration key, row) -> [(run_id, folder)]. Rows: 'G' (Gaussian hills from
scratch), 'GC' (C from G), 'GS' (S from G), 'CS' (S from C). Main-figure keys go through
common.run_ids (same runs as results_figs_v1); the keys common.run_ids does not know (G row
single network, slotted cylinders from scratch with soft / hard bounds, chained route) are
added here. Every id is checked against exclusions.py and RM_TC3_chainB_hard_*.
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style_supp as ss                  # noqa: E402  (puts results_figs_v1/scripts on the path)
import common as c                       # noqa: E402
import numpy as np                       # noqa: E402

OUT = c.paths.OUT_SUPP
c.FIGS, c.DATA = os.path.join(OUT, "figs"), os.path.join(OUT, "data")
c.fs.FIGDIR = c.FIGS
sx, dm, fs = c.sx, c.dm, c.fs

# Chained route (C_TC2to3_chainB_*, first set): off unless switched on.
INCLUDE_CHAIN = os.environ.get("INCLUDE_CHAIN", "0") == "1"
CHAIN_BASE = "C_TC2to3_chainB_strat2"     # strategy 2 = the TAPT-PINN setting of Stage C

ROWS = ["G", "GC", "GS", "CS"]
ROW_TC = {"G": 1, "GC": 2, "GS": 3, "CS": 3}
ROW_LABEL = {"G": "G", "GC": "C from G", "GS": "S from G", "CS": "S from C"}

# configuration key -> style key (style_ext / style_supp) and label in words
STYLE = {"scratch": "scratch", "tapt": "tapt", "mis": "mis", "fwo": "fwo",
         "nopc": "s_nopc", "scratch_k1": "s_k1_scratch", "tapt_k1": "s_k1_tapt",
         "none": "none", "soft": "soft", "hard": "hard",
         "rm_none": "s_rm_none", "rm_soft": "s_rm_soft", "rm_hard": "s_rm_hard",
         "chain": "s_chain"}
LABEL = {k: sx.LABEL[v] for k, v in STYLE.items()}

# the three line-figure columns
COLS = [("Alignment", ["scratch", "tapt", "mis", "fwo"] + (["chain"] if INCLUDE_CHAIN else [])),
        ("Design ablations", ["tapt", "nopc", "scratch_k1", "tapt_k1", "scratch"]),
        ("Bounds", ["none", "soft", "hard", "rm_none", "rm_soft", "rm_hard"])]


def cell_confs(col, row):
    """Configurations drawn in one line-figure cell, in legend order."""
    if row == "G":
        return {0: ["scratch"], 1: ["scratch", "scratch_k1"], 2: []}[col]
    if col == 0:
        return [k for k in COLS[0][1] if ids(k, row)]
    if col == 1:
        return [k for k in ("tapt", "nopc", "scratch_k1", "tapt_k1")]
    return list(COLS[2][1]) if row == "CS" else []


def ids(conf, row):
    S = c.SEEDS
    if row == "G":
        out = {"scratch": c.run_ids("scratch_G", "GC"),
               "scratch_k1": [(f"RA_PT-TC1_noSplit_seed{s}", c.MCR) for s in S]}.get(conf, [])
    elif conf in ("rm_none", "rm_soft", "rm_hard"):
        out = ([(f"RM_TC3_scratch_{conf[3:]}_seed{s}", c.F2) for s in S]
               if row == "CS" else [])
    elif conf == "chain":
        out = ([(f"{CHAIN_BASE}_seed{s}", c.F1) for s in S]
               if (INCLUDE_CHAIN and row == "CS") else [])
    else:
        out = c.run_ids(conf, row, "stageA")
    for rid, f in out:
        assert not c.ex.is_excluded(rid) and "chainB_hard" not in rid, rid
        assert os.path.isfile(os.path.join(f, rid, "pred_fixed.npy")), (rid, f)
    return out


def has_end(rid, folder):
    return os.path.isfile(os.path.join(folder, rid, "pred_boundary_end.npy"))


def line(ax, x, y, conf, **kw):
    """common.line with the configuration's style key and open / filled marker."""
    k = STYLE[conf]
    mfc = ss.MFC.get(k)
    if mfc:
        kw.setdefault("mfc", mfc)
        kw.setdefault("mew", 0.9)
    return c.line(ax, x, y, k, label=LABEL[conf], **kw)


def band(ax, x, Y, conf, alpha=0.12):
    """seed min-to-max band."""
    ax.fill_between(x, Y.min(0), Y.max(0), color=sx.COLOR[STYLE[conf]], alpha=alpha, lw=0,
                    zorder=2)


def empty_cell(ax, note):
    ax.set_axis_off()
    ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center", fontsize=8,
            color="0.35")


def route_words(row):
    return ROW_LABEL[row]


def mass(h):
    return float(np.sum(h * dm.cos_lat) * dm.dA)
