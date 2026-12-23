#!/usr/bin/env python3
"""Fig02_schematic: window-wise training from scratch (a) and TAPT-PINN (b), drawn with maps.

Each window is a small map of the predicted h at the end of that window (t = 1.25, 2.5, 3.75
from pred_boundary_end.npy, the window that ENDS there; t = 5 from pred_fixed.npy[12], window
4), each from the network of that window:
  (a)     slotted cylinders from scratch, A_PT-TC3_seed44 (folder 1; Fig04 median seed)
  source  cosine bells from scratch,      A_PT-TC2_seed42 (folder 1; source of the transfer)
  target  TAPT-PINN cosine bells -> slotted cylinders, RB_TC2to3_full_seed44 (folder 2; Fig04)
The tiny maps on the left are the exact h0 (dm.IC on the 150 x 75 grid).
Arrows: solid black = initial condition, dashed blue = weights. Words in the figure: source,
target, initial condition, weights only.
Style from style_ext / common unchanged. Layout check CSV, read list and run list go to
FIG_AUX_DIR (a temporary folder if unset), not into results_figs_v1/data."""
import os
import json
import tempfile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle

import common as c
from common import sx

NAME = "Fig02_schematic"
c.DATA = os.environ.get("FIG_AUX_DIR") or tempfile.mkdtemp(prefix="fig02_aux_")
os.makedirs(c.DATA, exist_ok=True)

RUNS = {"a": ("A_PT-TC3_seed44", c.F1, 3),
        "source": ("A_PT-TC2_seed42", c.F1, 2),
        "target": ("RB_TC2to3_full_seed44", c.F2, 3)}
GREY, BLUE, ORANGE = sx.COLOR["scratch"], sx.COLOR["tapt"], sx.COLOR["hard"]
IC_COL, WT_COL = "black", sx.COLOR["tapt"]
DASH = (0, (2.6, 1.3))


def window_fields(rid, folder):
    """h at the end of windows 1..4, each from its own window network."""
    for f in ("pred_fixed.npy", "pred_boundary_end.npy"):
        p = os.path.join(folder, rid, f)
        if not os.path.exists(p):
            raise SystemExit(f"STOP: field not found: {p}")
    e, p = c.pred_end(rid, folder), c.pred(rid, folder)
    return [e[0], e[1], e[2], p[12]]


def check_runs():
    """The run names must agree with the Fig04 run list and with the transfer's source."""
    with open(os.path.join(c.OUT, "data", "_runs_Fig04_fields_final.json")) as f:
        fig4 = {(r["route"], r["conf"]): r["run_id"] for r in json.load(f)}
    assert fig4[("CS", "scratch")] == RUNS["a"][0], fig4
    assert fig4[("CS", "tapt")] == RUNS["target"][0], fig4
    with open(os.path.join(c.RUNS, RUNS["target"][0], "run_meta.json")) as f:
        src = json.load(f)["source"]
    assert src.startswith("PT-TC2(seed42"), src
    return src


def main():
    src = check_runs()
    CM = 1 / 2.54
    # v2 (2026-12-23): 12 cm wide; maps 1.72 x 0.86 cm, gaps 1.04 cm (asked 0.96; widened so the
    # h(t_k) labels clear the frames by about 1 mm)
    W = 12.0 * CM
    X0, bw, bh, G = 1.52 * CM, 1.72 * CM, 0.86 * CM, 1.04 * CM
    X = [X0 + i * (bw + G) for i in range(4)]
    Y_A = 0.20
    Y_S = Y_A + bh + 0.55
    Y_T = Y_S + bh + 0.58
    Y_AX = Y_T + bh + 0.32
    Y_LEG = Y_AX + 0.42
    H = Y_LEG + 0.14
    fig = plt.figure(figsize=(W, H), dpi=plt.rcParams["savefig.dpi"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")     # inches, y down

    def pic(x, ytop, w, h, field, col, lw=1.4):
        a = fig.add_axes([x / W, 1 - (ytop + h) / H, w / W, h / H])
        c.draw_field(a, field)
        a.set_xlim(0, 2 * np.pi); a.set_ylim(-np.pi / 2, np.pi / 2)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set(color=col, linewidth=lw, visible=True)
        return a

    def arr(p, q, col, ls="-", lw=1.3, ms=8):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, shrinkA=0,
                                     shrinkB=0, color=col, lw=lw, linestyle=ls,
                                     joinstyle="miter", capstyle="butt"))

    rng = np.random.default_rng(2)

    def randnet(xc, yc, s=0.50 * CM, dy=0.09):
        cols = [[(xc - s / 2, yc + d) for d in (-dy / 2, dy / 2)],
                [(xc, yc + d) for d in (-dy, 0, dy)], [(xc + s / 2, yc)]]
        for A, B in zip(cols, cols[1:]):
            for p in A:
                for q in B:
                    ax.plot(*zip(p, q), color="#999999", lw=rng.uniform(0.3, 1.6), zorder=1)
        for cc in cols:
            for p in cc:
                ax.add_patch(Circle(p, 0.022, fc="white", ec="#666666", lw=0.7, zorder=2))
        return yc - dy - 0.022                      # top of the icon

    used, ranges, labels = [], {}, []
    TW, TH, TX = 0.56 * CM, 0.28 * CM, 0.42 * CM   # tiny h0 map: width, height, left edge

    def row(ytop, key, col, lab, weights=True, rand=True):
        rid, folder, tc = RUNS[key]
        F = window_fields(rid, folder)
        ranges[key] = [(float(f.min()), float(f.max())) for f in F]
        used.append(dict(row=key, run_id=rid, folder=folder,
                         files=["pred_boundary_end.npy[0:3]", "pred_fixed.npy[12]"]))
        y_ic = ytop + (0.28 if weights else 0.5) * bh
        y_wt = ytop + 0.72 * bh
        for i, x in enumerate(X):
            pic(x, ytop, bw, bh, F[i], col)
            ax.text(x + bw / 2, ytop + bh + 0.12, lab % (i + 1), ha="center", va="center",
                    color=col)
            if i < 3:
                arr((x + bw + 0.04, y_ic), (x + bw + G - 0.04, y_ic), IC_COL)
                if weights:
                    arr((x + bw + 0.04, y_wt), (x + bw + G - 0.04, y_wt), WT_COL, DASH)
                else:                                   # target: h(t_k) handed on
                    labels.append(ax.text(x + bw + G / 2, y_ic - 0.075, rf"$h(t_{i + 1})$",
                                          ha="center", va="bottom", color="black"))
        # exact h0 (tiny map) -> window 1 (initial condition)
        yi = ytop + TH / 2 if rand else ytop + 0.5 * bh
        pic(TX, yi - TH / 2, TW, TH, c.h0(tc), "#222222", 0.7)
        arr((TX + TW + 0.04, yi), (X0 - 0.04, yi), IC_COL)
        if not rand:
            labels.append(ax.text(TX + TW / 2, yi - TH / 2 - 0.035, r"$h_0$", ha="center",
                                  va="bottom", color="black"))
        if rand:                                       # random weights -> window 1
            xn = TX + TW / 2
            yn = ytop + TH + 0.045 + 0.09 + 0.022     # icon top 0.045 in below the tiny map
            top = randnet(xn, yn)
            assert top - (ytop + TH) > 0.03, "network icon touches the tiny map"
            arr((xn + 0.25 * CM + 0.05, yn), (X0 - 0.04, yn), WT_COL, DASH)
        return F

    ax.text(0.02, 0.02, "(a)", ha="left", va="top", fontsize=sx.FONT_LETTER)
    row(Y_A, "a", GREY, r"$N_{%d}$")
    ax.text(0.02, Y_S - 0.34, "(b)", ha="left", va="top", fontsize=sx.FONT_LETTER)
    row(Y_S, "source", BLUE, r"$N_{%d}^{s}$")
    row(Y_T, "target", ORANGE, r"$N_{%d}^{t}$", weights=False, rand=False)
    ax.text(0.09, Y_S + bh / 2, "source", rotation=90, ha="center", va="center", color=BLUE)
    ax.text(0.09, Y_T + bh / 2, "target", rotation=90, ha="center", va="center",
            color=ORANGE)
    # weights from each source window to the same target window
    for x in X:
        xa = x + bw / 2 + 0.20
        arr((xa, Y_S + bh + 0.05), (xa, Y_T - 0.05), WT_COL, DASH, lw=2.0, ms=10)
    # time axis: window k between its two ticks (inner ticks in the middle of the gaps)
    tk = [X0 - G / 2] + [X[i] + bw + G / 2 for i in range(3)] + [X[3] + bw + 0.06]
    ax.plot([tk[0], tk[-1]], [Y_AX, Y_AX], color="#666666", lw=1)
    for x, s in zip(tk, ("0", "T/4", "T/2", "3T/4", "T")):
        ax.plot([x, x], [Y_AX - 0.04, Y_AX + 0.04], color="#666666", lw=1)
        ax.text(x, Y_AX + 0.15, f"${s}$", ha="center", va="center", color="#444444")
    ax.text(tk[-1] + 0.05, Y_AX, "$t$", ha="left", va="center", color="#444444")
    # key
    arr((0.45, Y_LEG), (0.85, Y_LEG), IC_COL)
    ax.text(0.92, Y_LEG, "initial condition", ha="left", va="center")
    arr((2.75, Y_LEG), (3.15, Y_LEG), WT_COL, DASH)
    ax.text(3.22, Y_LEG, "weights", ha="left", va="center")

    # clearance of the h labels (in inches) to the maps on both sides and to the arrow
    sx.bold_all(fig)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for t in labels:
        bb = t.get_window_extent(r).transformed(inv)
        x0, x1 = sorted((bb.x0, bb.x1)); y0, y1 = sorted((bb.y0, bb.y1))
        print(f"label {t.get_text():10s} width {(x1 - x0) / CM:.2f} cm, x {x0 / CM:.2f}.."
              f"{x1 / CM:.2f} cm, bottom {y1:.3f} in")
    for i in range(3):
        print(f"gap {i + 1}: {(X[i] + bw) / CM:.2f}..{X[i + 1] / CM:.2f} cm, arrow y "
              f"{Y_T + 0.5 * bh:.3f} in")
    for k, rr in ranges.items():
        print(f"{k:7s} {RUNS[k][0]}: h range per window end " +
              ", ".join(f"[{a:.3f}, {b:.3f}]" for a, b in rr))
    print(f"transfer source in run_meta: {src}")
    c.save(fig, NAME)
    c.finish(NAME, used)
    print(f"aux files (layout check, read list): {c.DATA}")


if __name__ == "__main__":
    main()
