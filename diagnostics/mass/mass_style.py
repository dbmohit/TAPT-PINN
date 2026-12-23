#!/usr/bin/env python3
"""
mass_style.py -- ONE place for the colour, line style and label of every configuration,
so that a configuration looks the same in every mass figure.

Design follows results/plots/analysis/plot_f3_mass.py / plot_f14_rm_mass.py /
plot_f19_hardbound_mass.py through figstyle.py (copied unchanged next to this file):
fs.C_ARM / fs.LS_ARM / fs.LABEL_ARM for the RB arms (incl. scratch and misaligned),
fs.C_MODE / fs.MODE_LABEL / fs.LS_ROUTE for the RM bound modes and routes. Entries that
figstyle does not have (strategies 1, 2, 3, unified of the Stage B/C campaign, the
Stage-A scratch baseline) are added below, once.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (paths.py)
import paths  # noqa: E402
sys.path.insert(0, paths.FIG_MAIN)  # figstyle.py
import figstyle as fs  # noqa: E402  (unchanged copy of results/plots/analysis/figstyle.py)

OUT = paths.OUT_MASS
fs.FIGDIR = OUT                      # fs.save() writes PNG (300 dpi) + PDF here, not figures_v2

# ---- new entries (not in figstyle) -------------------------------------------------
NEW = {
    # key        colour      line style            label
    "A_scratch": (fs.C_ARM["scratch"], fs.LS_ARM["scratch"], "from scratch (Stage A), folder 1"),
    "S1":        ("#332288", (0, (6, 1.5, 1.5, 1.5)), "strategy 1, folder 1"),
    "S2":        ("#56B4E9", "-", "TAPT-PINN, strategy 2, folder 1"),
    "S3":        ("#882255", (0, (5, 1.3)), "first-window-only, strategy 3, folder 1"),
    "unified":   ("#999933", (0, (3, 1.2, 1, 1.2, 1, 1.2)), "unified, folder 1"),
}


def style(row):
    """(colour, linestyle, label) of the configuration of one run / config row."""
    fam, arm, route = row["family"], row["arm"], row["route"]
    if fam == "A":
        return NEW["A_scratch"]
    if fam in ("B", "C"):
        return NEW[arm]
    if fam == "RM":
        return (fs.C_MODE[arm], fs.LS_ROUTE[route], fs.MODE_LABEL[arm])
    if fam == "RBx":
        return (fs.C_ARM["misaligned"], fs.LS_ARM["misaligned"], "misaligned, folder 2")
    if fam == "RB":
        lab = {"full": "TAPT-PINN full ($K{=}4$, PCGrad), folder 2"}.get(arm, fs.LABEL_ARM[arm])
        return (fs.C_ARM[arm], fs.LS_ARM[arm], lab)
    if fam == "RA":
        return (fs.C_ARM[arm], fs.LS_ARM[arm], fs.LABEL_ARM[arm])
    raise KeyError(fam)
