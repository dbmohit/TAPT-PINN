#!/usr/bin/env python3
"""Fig01_test_cases: the three initial conditions and the deformational wind (Figure 1).

Rows: Gaussian hills, cosine bells, slotted cylinders. Left (a, c, e): exact h0 on the sphere,
orthographic view centred at lambda = pi, theta = 0. Right (b, d, f): the same h0 in longitude
and latitude (0..2 pi) with the wind of Eq. (2) at t = T/4 on top. One shared colour bar for h.

h0 is diagnostics_matrix.IC (dm.IC, the function the training and diagnostics code use),
evaluated on a fine grid for drawing; the range check uses the 150 x 75 evaluation grid.
Wind (T = 5, R = 1, lambda' = lambda - 2 pi t / T):
  u = (10R/T) sin^2(lambda') sin(2 theta) cos(pi t/T) + (2 pi R/T) cos(theta)
  v = (10R/T) sin(2 lambda') cos(theta) cos(pi t/T)
Style (fonts, colormap, levels, map ticks, panel letters, save) comes from style_ext /
common unchanged. No data file is read or written. The layout check CSV and the read list go
to FIG_AUX_DIR (a temporary folder if unset), not into results_figs_v1/data."""
import os
import sys
import tempfile
import numpy as np
import matplotlib.pyplot as plt

import common as c
from common import sx, dm

NAME = "Fig01_test_cases"
c.DATA = os.environ.get("FIG_AUX_DIR") or tempfile.mkdtemp(prefix="fig01_aux_")
os.makedirs(c.DATA, exist_ok=True)

T, R = 5.0, 1.0
T_WIND = T / 4
ROWS = [(1, "Gaussian hills"), (2, "Cosine bells"), (3, "Slotted cylinders")]
EXPECT = {1: (0.0, 0.956), 2: (0.1, 0.997), 3: (0.1, 1.0)}   # h0 range on the 150 x 75 grid
LAM0 = np.pi                                                   # centre of the orthographic view
NQ_LON, NQ_LAT = 16, 8                                         # arrows
U_REF = 2.0                                                    # reference arrow


def wind(lam, th, t):
    lp = lam - 2 * np.pi * t / T
    ct = np.cos(np.pi * t / T)
    u = 10 * R / T * np.sin(lp) ** 2 * np.sin(2 * th) * ct + 2 * np.pi * R / T * np.cos(th)
    v = 10 * R / T * np.sin(2 * lp) * np.cos(th) * ct
    return u, v


def ortho_image(tc, n=700):
    """h0 on an n x n image of the visible hemisphere (orthographic, centre lambda=pi, theta=0)."""
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    rho2 = X ** 2 + Y ** 2
    inside = rho2 <= 1
    z = np.sqrt(np.clip(1 - rho2, 0, None))
    th = np.arcsin(np.clip(Y, -1, 1))
    lam = LAM0 + np.arctan2(X, z)
    h = dm.IC[tc](lam, th)
    return x, np.ma.masked_where(~inside, h)


def ortho_xy(lam, th):
    return np.cos(th) * np.sin(lam - LAM0), np.sin(th), np.cos(th) * np.cos(lam - LAM0)


def graticule(ax):
    kw = dict(color="white", ls=(0, (3, 2)), lw=0.45, zorder=3)
    t = np.linspace(-np.pi / 2, np.pi / 2, 200)
    for lam in np.arange(np.pi / 2, 3 * np.pi / 2 + 1e-9, np.pi / 4)[1:-1]:   # meridians
        x, y, _ = ortho_xy(np.full_like(t, lam), t)
        ax.plot(x, y, **kw)
    lam = np.linspace(np.pi / 2, 3 * np.pi / 2, 200)
    for th in (-np.pi / 4, 0, np.pi / 4):                                      # parallels
        x, y, _ = ortho_xy(lam, np.full_like(lam, th))
        ax.plot(x, y, **kw)
    a = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(a), np.sin(a), color="black", lw=0.8, zorder=4)


def main():
    W = sx.WIDTH
    # layout in inches: row label | sphere D | gap | latitude labels | map 2D x D | right pad
    RL, GAP, YL, RP = 0.24, 0.14, 0.62, 0.17
    D = (W - RL - GAP - YL - RP) / 3
    TOP, RG, XB, PB = 0.05, 0.10, 0.46, 0.05
    H = TOP + 3 * D + 2 * RG + XB + PB
    fig = plt.figure(figsize=(W, H), dpi=plt.rcParams["savefig.dpi"])

    def rect(x, ytop, w, h):
        return [x / W, 1 - (ytop + h) / H, w / W, h / H]

    # fine grid for the flat maps (cell centres, 0..2 pi)
    nl, nt = 720, 360
    lamf = (np.arange(nl) + 0.5) * 2 * np.pi / nl
    thf = -np.pi / 2 + (np.arange(nt) + 0.5) * np.pi / nt
    LF, TF = np.meshgrid(lamf, thf)
    # arrows at the centres of a 16 x 8 grid, the same in every row
    lq = (np.arange(NQ_LON) + 0.5) * 2 * np.pi / NQ_LON
    tq = -np.pi / 2 + (np.arange(NQ_LAT) + 0.5) * np.pi / NQ_LAT
    LQ, TQ = np.meshgrid(lq, tq)
    UQ, VQ = wind(LQ, TQ, T_WIND)
    smax = float(np.hypot(UQ, VQ).max())
    qkw = dict(color="white", edgecolor="black", linewidth=0.45, pivot="middle",
               angles="xy", scale_units="xy", scale=U_REF / 0.42, width=0.0055,
               headwidth=3.6, headlength=3.8, headaxislength=3.4, zorder=6)

    checks, k = [], 0
    for i, (tc, name) in enumerate(ROWS):
        ytop = TOP + i * (D + RG)
        # (a, c, e) sphere
        ax = fig.add_axes(rect(RL, ytop, D, D))
        x, img = ortho_image(tc)
        im = ax.pcolormesh(x, x, img, cmap=sx.FIELD_CMAP, norm=sx.FIELD_NORM,
                           shading="nearest", rasterized=True)
        graticule(ax)
        ax.set_xlim(-1.02, 1.02); ax.set_ylim(-1.02, 1.02); ax.set_aspect("equal")
        ax.axis("off")
        sx.panel_letter(ax, 2 * i, on_map=True)
        fig.text(0.5 * RL / W, 1 - (ytop + D / 2) / H, name, rotation=90,
                 ha="center", va="center")
        # (b, d, f) longitude-latitude map with wind
        am = fig.add_axes(rect(RL + D + GAP + YL, ytop, 2 * D, D))
        am.pcolormesh(lamf, thf, dm.IC[tc](LF, TF), cmap=sx.FIELD_CMAP, norm=sx.FIELD_NORM,
                      shading="nearest", rasterized=True)
        c.field_axes(am, xlabel=(i == 2), ylabel=True)
        if i < 2:
            am.tick_params(labelbottom=False)
        yl = am.get_yticklabels()             # end labels inside the map height (rows close)
        yl[0].set_va("bottom"); yl[-1].set_va("top")
        q = am.quiver(LQ, TQ, UQ, VQ, **qkw)
        # letter in the free gap left of the latitude labels (not on the arrows)
        fig.text((RL + D + 0.04) / W, 1 - ytop / H, f"({'abcdef'[2 * i + 1]})",
                 ha="left", va="top", fontsize=sx.FONT_LETTER, fontweight="bold")
        if i == 2:
            am.quiverkey(q, 0.955, -0.215, U_REF, rf"$|\mathbf{{u}}| = {U_REF:g}$",
                         labelpos="W", coordinates="axes", labelsep=0.06,
                         fontproperties=dict(weight="bold", size=sx.FONT))
        # checks on the 150 x 75 evaluation grid
        h = c.h0(tc)
        lo, hi = EXPECT[tc]
        ok = abs(h.min() - lo) < 5e-4 and abs(h.max() - hi) < 5e-4
        checks.append((name, float(h.min()), float(h.max()), lo, hi, ok))
        k += 2
    # shared colour bar for h under the sphere column and the latitude labels (the band of the
    # longitude labels of the right column, otherwise empty)
    x0, x1 = RL + 0.04, RL + D + GAP + YL - 0.30
    cax = fig.add_axes(rect(x0, TOP + 3 * D + 2 * RG + 0.10, x1 - x0, 0.075))
    cb = c.field_colorbar(fig, im, cax=cax)
    cb.set_label(r"$h_0$")

    # slot orientation: first cylinder (5 pi/6) open to the north, second (7 pi/6) to the south
    f3 = dm.IC[3]
    # (on the centre meridian of each cylinder, theta = +-0.4 inside the radius 0.5)
    north1, south1 = f3(5 * np.pi / 6, 0.4), f3(5 * np.pi / 6, -0.4)
    north2, south2 = f3(7 * np.pi / 6, 0.4), f3(7 * np.pi / 6, -0.4)
    slots_ok = (north1 == 0.1 and south1 == 1.0 and north2 == 1.0 and south2 == 0.1)
    for name, mn, mx, lo, hi, ok in checks:
        print(f"CHECK h0 range {name}: {mn:.4f} to {mx:.4f} (expected {lo} to {hi}) "
              f"{'PASS' if ok else 'MISMATCH'}")
    print(f"CHECK slots: cylinder 5pi/6 h(0.4)={north1}, h(-0.4)={south1}; cylinder 7pi/6 "
          f"h(0.4)={north2}, h(-0.4)={south2} -> {'PASS' if slots_ok else 'MISMATCH'}")
    print(f"wind at t = T/4: max |u| on the arrow grid {smax:.3f}; reference arrow {U_REF:g}; "
          f"{NQ_LON} x {NQ_LAT} arrows")
    c.save(fig, NAME)
    c.finish(NAME, [])
    print(f"aux files (layout check, read list): {c.DATA}")
    if not all(ch[-1] for ch in checks) or not slots_ok:
        sys.exit("check failed")


if __name__ == "__main__":
    main()
