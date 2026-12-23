#!/usr/bin/env python3
"""
style_supp.py -- extends style_ext.py (results_figs_v1) with the Supplement configurations.

style_ext.py is imported unchanged; nothing in it is redefined. Only NEW keys are added to
its LABEL / COLOR / MARKER / LS dicts (in memory), plus MFC (marker face: None = filled
in the line colour, "white" = open marker), which style_ext does not have.

  key            label                           colour   marker  line    fill
  s_nopc         No projection (PCGrad off)      #56B4E9  v       dotted  filled
  s_k1_scratch   Single network, from scratch    #555555  o       dotted  open
  s_k1_tapt      Single network, TAPT-PINN       #0072B2  s       dotted  open
  s_rm_none      From scratch, no bound          #555555  o       dotted  open
  s_rm_soft      From scratch, soft              #009E73  ^       dotted  open
  s_rm_hard      From scratch, hard              #D55E00  X       dotted  open
  s_chain        Chained (C from G, then S)      #009E73  P       dash-dot filled (INCLUDE_CHAIN)
"""
import os
import sys

sys.dont_write_bytecode = True
MAIN_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main")
if MAIN_SCRIPTS not in sys.path:
    sys.path.insert(0, MAIN_SCRIPTS)

import style_ext as sx                   # noqa: E402

DOT = ":"
NEW = {
    "s_nopc":       ("No projection (PCGrad off)",   "#56B4E9", "v", DOT, None),
    "s_k1_scratch": ("Single network, from scratch", "#555555", "o", DOT, "white"),
    "s_k1_tapt":    ("Single network, TAPT-PINN",    "#0072B2", "s", DOT, "white"),
    "s_rm_none":    ("From scratch, no bound",       "#555555", "o", DOT, "white"),
    "s_rm_soft":    ("From scratch, soft",           "#009E73", "^", DOT, "white"),
    "s_rm_hard":    ("From scratch, hard",           "#D55E00", "X", DOT, "white"),
    "s_chain":      ("Chained (C from G, then S)",   "#009E73", "P", sx.DASHDOT, None),
}
for k, (lab, col, mk, ls, _) in NEW.items():
    assert k not in sx.CONF, k           # extend only, never override
    sx.LABEL[k], sx.COLOR[k], sx.MARKER[k], sx.LS[k] = lab, col, mk, ls
MFC = {k: v[4] for k, v in NEW.items()}  # keys of style_ext.CONF: None (filled)


def panel_letter(ax, i, on_map=False, **kw):
    """style_ext.panel_letter for (a)..(p); continues the alphabet for i >= 16 (FigS07 has
    18 panels) with exactly the same text style."""
    if i < 16:
        return sx.panel_letter(ax, i, on_map=on_map, **kw)
    if on_map:
        from matplotlib import patheffects as pe
        kw.setdefault("color", "white")
        kw.setdefault("path_effects", [pe.withStroke(linewidth=1.6, foreground="black")])
    sx.fs.panel_letter(ax, f"({'abcdefghijklmnopqrstuvwxyz'[i]})", **kw)
