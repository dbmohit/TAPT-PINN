#!/usr/bin/env python3
"""Fig06_training in two versions, plus the window-start heatmap as a Supplement figure.
Plotting only: every value comes from the existing data CSVs written by fig06_training.py
and figS_window_start.py; nothing is recomputed from the runs.

  data/Fig06_training.csv      rows panel == "a, b": route, configuration, step, total_mean,
                               total_min, total_max (seed mean and min to max of the total
                               loss PDE + IC per epoch, three seeds)
  data/FigS_window_start.csv   route, configuration, window, run_id_seed (seed or "mean"),
                               loss_first_epoch, sd_ddof1 (on the "mean" rows)

Fig06_training_A      (a, b) training loss only, taller panels.
Fig06_training_B      (a, b) as in A; (c, d) annotated heatmaps of the window-start loss
                      (seed mean, log colour scale shared by (c) and (d), cividis), with
                      the ratio From scratch / TAPT-PINN per window under each heatmap.
FigS_window_start_heatmap   the heatmaps of B alone.
Checks: every cell value equals the FigS_window_start.csv seed mean and the expected values
(3 significant digits); the ratios for k = 2..4 equal the expected ratios.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import common as c

ROUTES = [("GC", "C (from G)"), ("CS", "S (from C)")]
BND = {"scratch": (4500, 9000, 13500), "tapt": (3750, 7500, 11250)}
BND_LS = {"scratch": (0, (1, 1.6)), "tapt": (0, (3, 1.2, 1, 1.2))}
ORDER = ["scratch", "mis", "fwo", "tapt"]       # heatmap rows, top to bottom
ROWNAME = {"scratch": "From scratch", "mis": "Misaligned", "fwo": "First-window-only",
           "tapt": "TAPT-PINN"}
CMAP = "cividis"
EXPECTED = {  # (route, conf) -> k = 1..4, as given (3 significant digits)
    ("GC", "tapt"): ["0.0430", "0.0183", "0.0204", "0.0235"],
    ("GC", "scratch"): ["0.118", "0.586", "0.504", "1.326"],
    ("GC", "mis"): ["0.0435", "0.588", "0.502", "0.887"],
    ("GC", "fwo"): ["0.0419", "0.816", "0.794", "2.132"],
    ("CS", "tapt"): ["0.0694", "0.0439", "0.0453", "0.0495"],
    ("CS", "scratch"): ["0.192", "1.750", "2.144", "8.435"],
    ("CS", "mis"): ["0.0716", "0.687", "0.540", "0.762"],
    ("CS", "fwo"): ["0.0684", "3.302", "2.307", "8.538"],
}
EXP_RATIO = {"GC": ["32", "25", "56"], "CS": ["40", "47", "170"]}   # k = 2..4


def sig3(v):
    return np.format_float_positional(v, precision=3, unique=False, fractional=False, trim="k")


def ratio_txt(r):
    return f"×{r:.0f}" if r >= 10 else f"×{r:.2g}"


def load():
    tr = pd.read_csv(os.path.join(c.DATA, "Fig06_training.csv"))
    tr = tr[tr.panel == "a, b"]
    ws = pd.read_csv(os.path.join(c.DATA, "FigS_window_start.csv"), dtype={"run_id_seed": str})
    return tr, ws


def loss_panels(axes, tr):
    for j, (route, title) in enumerate(ROUTES):
        ax = axes[j]
        for cf in ("scratch", "tapt"):
            d = tr[(tr.route == route) & (tr.configuration == c.sx.LABEL[cf])].sort_values("step")
            step, m = d.step.to_numpy(), d.total_mean.to_numpy()
            ax.fill_between(step, d.total_min, d.total_max, color=c.sx.COLOR[cf], alpha=0.18,
                            lw=0)
            ax.plot(step, m, color=c.sx.COLOR[cf], ls=c.sx.LS[cf], lw=0.8, zorder=3)
            ax.plot(step[::500], m[::500], ls="", marker=c.sx.MARKER[cf], ms=3.6,
                    color=c.sx.COLOR[cf], mec="white", mew=0.4, zorder=4)
            for b in BND[cf]:
                ax.axvline(b, color=c.sx.COLOR[cf], ls=BND_LS[cf], lw=1.0, zorder=1)
        ax.set_yscale("log")
        ax.set_xlim(0, 18000)
        ax.set_xticks([0, 4500, 9000, 13500, 18000])
        ax.set_xlabel("Optimiser step")
        ax.set_title(title)
        if j == 0:
            ax.set_ylabel("Total loss (PDE + IC)")
        c.sx.panel_letter(ax, j)
    lo = min(a.get_ylim()[0] for a in axes); hi = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(lo, hi)


def loss_legend(fig):
    H = [Line2D([], [], color=c.sx.COLOR["scratch"], lw=1.2, marker=c.sx.MARKER["scratch"],
                ms=3.6),
         Line2D([], [], color=c.sx.COLOR["tapt"], lw=1.2, marker=c.sx.MARKER["tapt"], ms=3.6),
         Patch(color="0.6", alpha=0.3, lw=0),
         Line2D([], [], color=c.sx.COLOR["scratch"], ls=BND_LS["scratch"], lw=1.0),
         Line2D([], [], color=c.sx.COLOR["tapt"], ls=BND_LS["tapt"], lw=1.0)]
    L = ["From scratch, seed mean", "TAPT-PINN, seed mean", "Seed minimum to maximum",
         "From scratch window boundary (every 4500 steps)",
         "TAPT-PINN window boundary (every 3750 steps)"]
    return H, L


def matrix(ws, route):
    """4 x 4 seed means (rows ORDER, columns k = 1..4), seed values, sd."""
    M = np.zeros((4, 4)); SD = np.zeros((4, 4)); rows = []
    for i, cf in enumerate(ORDER):
        for k in range(1, 5):
            d = ws[(ws.route == route) & (ws.configuration == c.sx.LABEL[cf]) & (ws.window == k)]
            mr = d[d.run_id_seed == "mean"]
            assert len(mr) == 1
            seeds = d[d.run_id_seed != "mean"].sort_values("run_id_seed")
            assert len(seeds) == 3
            M[i, k - 1] = mr.loss_first_epoch.iloc[0]
            SD[i, k - 1] = mr.sd_ddof1.iloc[0]
            rows.append(dict(route=route, configuration=ROWNAME[cf], window=k,
                             seed_mean=M[i, k - 1], printed=sig3(M[i, k - 1]),
                             sd_ddof1=SD[i, k - 1],
                             seed_min=seeds.loss_first_epoch.min(),
                             seed_max=seeds.loss_first_epoch.max(),
                             **{f"seed{s}": v for s, v in
                                zip(seeds.run_id_seed, seeds.loss_first_epoch)}))
    return M, rows


def heatmap(ax, axr, M, norm, route, show_rows, name):
    im = ax.imshow(M, cmap=CMAP, norm=norm, aspect="auto", interpolation="nearest")
    cm = plt.get_cmap(CMAP)
    for i in range(4):
        for k in range(4):
            r, g, b, _ = cm(norm(M[i, k]))
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            ax.text(k, i, sig3(M[i, k]), ha="center", va="center",
                    color="black" if lum > 0.45 else "white")
    ax.set_xticks(range(4))
    ax.tick_params(axis="x", length=0, labelbottom=False)   # k labels under the ratio row
    ax.set_yticks(range(4))
    ax.set_yticklabels([ROWNAME[cf] for cf in ORDER] if show_rows else [])
    ax.tick_params(axis="y", length=0)
    ax.set_title(dict(ROUTES)[route])
    # ratio row: From scratch / TAPT-PINN per window
    R = M[0] / M[3]
    axr.set_xlim(-0.5, 3.5); axr.set_ylim(0, 1)
    for k in range(4):
        axr.text(k, 0.5, ratio_txt(R[k]), ha="center", va="center")
    for x in (0.5, 1.5, 2.5):
        axr.axvline(x, color="0.8", lw=0.6)
    axr.set_xticks(range(4)); axr.set_xticklabels([f"k = {k}" for k in range(1, 5)])
    axr.tick_params(axis="x", length=0)
    axr.set_yticks([0.5]); axr.tick_params(axis="y", length=0)
    axr.set_yticklabels(["From scratch /\nTAPT-PINN"] if show_rows else [])
    axr.set_xlabel("Window")
    return im, R


def heat_block(fig, gs_c, gs_d, gs_rc, gs_rd, ws, letters, name, out):
    Ms = {r: matrix(ws, r) for r, _ in ROUTES}
    allv = np.concatenate([Ms[r][0].ravel() for r, _ in ROUTES])
    norm = LogNorm(vmin=allv.min(), vmax=allv.max())
    axes, ratios = [], {}
    for j, ((route, _), g, gr) in enumerate(zip(ROUTES, (gs_c, gs_d), (gs_rc, gs_rd))):
        ax = fig.add_subplot(g); axr = fig.add_subplot(gr, sharex=ax)
        im, R = heatmap(ax, axr, Ms[route][0], norm, route, j == 0, name)
        # letter above the top-left cell (not on a printed value)
        ax.text(0.0, 1.03, f"({'abcd'[letters[j]]})", transform=ax.transAxes, ha="left",
                va="bottom", fontweight="bold", fontsize=c.sx.FONT_LETTER)
        ratios[route] = R
        axes += [ax, axr]
        for row in Ms[route][1]:
            out.append(dict(figure=name, **row,
                            ratio_scratch_over_tapt=R[row["window"] - 1]
                            if row["configuration"] == "From scratch" else np.nan))
        for i, cf in enumerate(ORDER):
            for k in range(4):
                v, e = Ms[route][0][i, k], EXPECTED[(route, cf)][k]
                # (1) CSV seed mean = expected value, at the precision the value is given
                c.check(name, f"{route} {ROWNAME[cf]} k={k + 1} CSV seed mean = expected",
                        v, e, note=f"CSV mean {v:.6g}")
                # (2) printed cell (3 s.f.) = expected value rounded to 3 s.f.
                c.check(name, f"{route} {ROWNAME[cf]} k={k + 1} printed cell (3 s.f.)",
                        float(sig3(v)), sig3(float(e)), note=f"printed {sig3(v)}")
        for k in range(1, 4):
            c.check(name, f"{route} ratio From scratch / TAPT-PINN k={k + 1}",
                    R[k], EXP_RATIO[route][k - 1], note=f"ratio {R[k]:.4g}")
    cb = fig.colorbar(im, ax=axes, location="right", fraction=0.04, pad=0.02, aspect=25)
    cb.set_label("Loss (PDE + IC), first epoch\nof window, seed mean (log)")
    return axes, cb, ratios


def save_csv(name, rows):
    c.write_csv(name, pd.DataFrame(rows))


def version_a(tr):
    name = "Fig06_training_A"
    fig = plt.figure(figsize=(c.sx.WIDTH, 3.35), layout="constrained")
    gs = fig.add_gridspec(1, 2)
    axes = [fig.add_subplot(gs[0, j]) for j in range(2)]
    loss_panels(axes, tr)
    H, L = loss_legend(fig)
    fig.legend(H, L, loc="outside lower center", ncol=2, framealpha=0.92)
    c.save(fig, name)
    pw = axes[0].get_position().width * fig.get_figwidth()
    ph = axes[0].get_position().height * fig.get_figheight()
    print(f"{name}: panel {pw:.2f} x {ph:.2f} in, height/width {ph / pw:.2f}")
    return ph / pw


def version_b(tr, ws, out):
    name = "Fig06_training_B"
    fig = plt.figure(figsize=(c.sx.WIDTH, 6.3), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[3.35, 2.95])
    gs = top.add_gridspec(1, 2)
    axes = [top.add_subplot(gs[0, j]) for j in range(2)]
    loss_panels(axes, tr)
    H, L = loss_legend(top)
    top.legend(H, L, loc="outside lower center", ncol=2, framealpha=0.92)  # once, under (a, b)
    gb = bot.add_gridspec(2, 2, height_ratios=[1.0, 0.145])
    hx, cb, R = heat_block(bot, gb[0, 0], gb[0, 1], gb[1, 0], gb[1, 1], ws, (2, 3), name, out)
    c.save(fig, name)
    return R


def heat_only(ws, out):
    name = "FigS_window_start_heatmap"
    fig = plt.figure(figsize=(c.sx.WIDTH, 2.95), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.145])
    heat_block(fig, gs[0, 0], gs[0, 1], gs[1, 0], gs[1, 1], ws, (0, 1), name, out)
    c.save(fig, name)


def main():
    tr, ws = load()
    hw = version_a(tr)
    out_b, out_s = [], []
    version_b(tr, ws, out_b)
    heat_only(ws, out_s)
    save_csv("Fig06_training_B", out_b)
    save_csv("FigS_window_start_heatmap", out_s)
    pd.DataFrame([dict(item="panel height / width (a)", value=round(hw, 3))]).to_csv(
        os.path.join(c.DATA, "_Fig06_training_A_panel.csv"), index=False)
    c.finish("Fig06_training_AB", [])


if __name__ == "__main__":
    main()
